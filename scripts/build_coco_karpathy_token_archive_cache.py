from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from archer.common import (  # noqa: E402
    ImageRecordDataset,
    decode_with_hidden,
    logits_to_image,
    load_clip,
    load_model,
    resolve_checkpoint,
)


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def image_lookup(roots: Iterable[Path]) -> dict[int, Path]:
    lookup: dict[int, Path] = {}
    for root in roots:
        for path in root.glob("*.jpg"):
            try:
                lookup[int(path.stem)] = path
            except ValueError:
                continue
    return lookup


def select_rows(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count <= 0 or count >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), count))
    return [rows[index] for index in indices]


def build_records(args) -> tuple[list[dict], list[dict], dict]:
    payload = json.loads(args.karpathy_json.read_text())
    lookup = image_lookup([args.coco_train2017, args.coco_val2017])
    by_split: dict[str, list[dict]] = {name: [] for name in ("train", "restval", "val", "test")}
    for item in payload["images"]:
        split = str(item["split"])
        if split not in by_split:
            continue
        image_id = int(item["cocoid"])
        path = lookup.get(image_id)
        if path is None:
            raise FileNotFoundError(f"COCO image {image_id} is absent from train2017/val2017")
        by_split[split].append(
            {
                "image_id": str(image_id),
                "filename": path.name,
                "image_path": str(path),
                "source": str(path.parent),
                "sentences": [str(sentence["raw"]).strip() for sentence in item["sentences"]],
            }
        )

    train_pool = by_split["train"] + by_split["restval"]
    chosen = {
        "train": select_rows(train_pool, args.train_images, args.subset_seed),
        "dev": select_rows(by_split["val"], args.dev_images, args.subset_seed + 1),
        "test": select_rows(by_split["test"], args.test_images, args.subset_seed + 2),
    }
    records: list[dict] = []
    captions: list[dict] = []
    for split in ("train", "dev", "test"):
        for item in chosen[split]:
            image_index = len(records)
            records.append({key: value for key, value in item.items() if key != "sentences"} | {"split": split, "label": None})
            for caption_index, caption in enumerate(item["sentences"]):
                captions.append(
                    {
                        "image_id": item["image_id"],
                        "image_index": image_index,
                        "caption_index": caption_index,
                        "caption": caption,
                        "split": split,
                    }
                )

    ids = [record["image_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Karpathy train/dev/test image IDs overlap")
    metadata = {
        "available_images": {name: len(rows) for name, rows in by_split.items()},
        "selected_images": {name: len(rows) for name, rows in chosen.items()},
        "selected_captions": {
            name: sum(1 for row in captions if row["split"] == name) for name in chosen
        },
    }
    return records, captions, metadata


@torch.no_grad()
def extract(args, records: list[dict], layers: Sequence[int], device: torch.device) -> dict:
    config = OmegaConf.load(args.config)
    config.model.vq_model.finetune_decoder = True
    config.model.vq_model.strict_length_assertion = False
    checkpoint = resolve_checkpoint(config, args.checkpoint)
    model = load_model(config, checkpoint, device).eval().requires_grad_(False)
    encode_image, _, clip_name = load_clip(device)
    loader = DataLoader(
        ImageRecordDataset(records, int(config.dataset.preprocessing.crop_size)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    tokens: list[torch.Tensor] = []
    masks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    originals: list[torch.Tensor] = []
    decoded: list[torch.Tensor] = []
    started = time.perf_counter()
    for batch_index, (images, _ids, _labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        z_quantized, _ = model.encode(images)
        tokens.append(z_quantized.squeeze(2).permute(0, 2, 1).half().cpu())
        logits, hidden = decode_with_hidden(model, z_quantized[:, :, :, : args.k], layers)
        grid = model.decoder.grid_size**2
        for layer in layers:
            masks[layer].append(hidden[layer][:, 1 : 1 + grid].half())
        originals.append(encode_image(images).half().cpu())
        decoded.append(encode_image(logits_to_image(model, logits)).half().cpu())
        done = min((batch_index + 1) * args.batch_size, len(records))
        print(f"[karpathy-cache] {done}/{len(records)}", flush=True)

    torch.save(torch.cat(tokens), args.output_dir / "token_full.pt")
    for layer in layers:
        torch.save(torch.cat(masks[layer]), args.output_dir / f"prepixel_layer_{layer}.pt")
    torch.save(torch.cat(originals), args.output_dir / "original_clip.pt")
    torch.save(torch.cat(decoded), args.output_dir / "decoded_clip.pt")
    return {
        "elapsed_sec": time.perf_counter() - started,
        "checkpoint": str(checkpoint),
        "clip": clip_name,
    }


def encode_captions(args, captions: list[dict], device: torch.device) -> None:
    path = args.output_dir / "text_clip.pt"
    _, encode_text, _ = load_clip(device)
    features = encode_text([row["caption"] for row in captions], batch_size=args.text_batch_size)
    torch.save(features.half(), path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--karpathy_json", type=Path, default=Path("data/coco/dataset_coco.json"))
    parser.add_argument("--coco_train2017", type=Path, default=Path("data/coco/train2017"))
    parser.add_argument("--coco_val2017", type=Path, default=Path("data/coco/val2017"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/coco_cache"))
    parser.add_argument("--train_images", type=int, default=5000)
    parser.add_argument("--dev_images", type=int, default=1000)
    parser.add_argument("--test_images", type=int, default=5000)
    parser.add_argument("--subset_seed", type=int, default=2027)
    parser.add_argument("--layers", default="3,5,7")
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--config", type=Path, default=Path("configs/one-d-piece_s256.yaml"))
    parser.add_argument("--checkpoint", default="checkpoints/one-d-piece_s256.bin")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--text_batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layers = parse_ints(args.layers)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    records, captions, metadata = build_records(args)
    extraction = extract(args, records, layers, device)
    encode_captions(args, captions, device)
    (args.output_dir / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    (args.output_dir / "captions.json").write_text(json.dumps(captions, indent=2) + "\n")
    report = {
        "protocol": "COCO Karpathy split",
        "karpathy_json": str(args.karpathy_json),
        "layers": layers,
        "K": args.k,
        **metadata,
        **extraction,
    }
    (args.output_dir / "cache_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
