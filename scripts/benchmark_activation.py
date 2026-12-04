import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archer.common import (  # noqa: E402
    load_clip,
    load_model,
    partial_decoder_mask_hidden,
    resolve_checkpoint,
)
from archer.heads import AttentionAccess  # noqa: E402


PHASE_COLUMNS = [
    "route",
    "phase",
    "gallery_size",
    "top_M",
    "batch_size",
    "wall_time_sec",
    "items_processed",
    "rgb_generated",
    "clip_image_calls",
    "index_bytes_per_item",
    "notes",
]

SUMMARY_COLUMNS = [
    "route",
    "gallery_size",
    "top_M",
    "batch_size",
    "activation_time_sec",
    "time_to_first_result_sec",
    "relative_to_full",
    "rgb_generated",
    "clip_image_calls",
    "shared_token_io_sec",
    "shared_model_startup_sec",
    "measurement_contract",
]


def write_csv(path: Path, rows: Iterable[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(device: torch.device, fn: Callable):
    sync(device)
    started = time.perf_counter()
    value = fn()
    sync(device)
    return value, time.perf_counter() - started


def normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def cpu_name() -> str:
    try:
        output = subprocess.check_output(
            "lscpu | grep 'Model name' | head -1", shell=True, text=True
        ).strip()
        return output.split(":", 1)[1].strip()
    except Exception:
        return platform.processor() or "unknown"


def split_payload(records: list[dict], captions: list[dict], split: str):
    image_indices = [i for i, row in enumerate(records) if row.get("split") == split]
    image_remap = {old: new for new, old in enumerate(image_indices)}
    caption_indices = [
        i
        for i, row in enumerate(captions)
        if int(row["image_index"]) in image_remap
    ]
    return image_indices, caption_indices


def load_gallery_tokens(args) -> tuple[torch.Tensor, torch.Tensor, float]:
    started = time.perf_counter()
    records = json.loads((args.coco_cache / "records.json").read_text())
    captions = json.loads((args.coco_cache / "captions.json").read_text())
    test_images, test_captions = split_payload(records, captions, "test")
    coco_tokens = torch.load(args.coco_cache / "token_full.pt", map_location="cpu")
    imagenet_tokens = torch.load(args.imagenet_cache / "token_full.pt", map_location="cpu")
    positive_count = min(len(test_images), args.gallery_size)
    distractor_count = args.gallery_size - positive_count
    if distractor_count > len(imagenet_tokens):
        raise ValueError(
            f"Need {distractor_count} distractors, but only {len(imagenet_tokens)} are cached."
        )
    gallery = torch.cat(
        [coco_tokens[test_images[:positive_count]], imagenet_tokens[:distractor_count]],
        dim=0,
    ).contiguous()
    text = torch.load(args.coco_cache / "text_clip.pt", map_location="cpu").float()
    generator = torch.Generator().manual_seed(args.query_seed)
    order = torch.randperm(len(test_captions), generator=generator)
    query = text[test_captions[int(order[0])]].unsqueeze(0)
    return gallery, query, time.perf_counter() - started


@torch.inference_mode()
def materialize_access_index(
    tokens: torch.Tensor,
    model,
    head,
    layer: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    output = torch.empty((len(tokens), 512), dtype=torch.float16)
    for start in range(0, len(tokens), batch_size):
        stop = min(start + batch_size, len(tokens))
        z = tokens[start:stop].permute(0, 2, 1).unsqueeze(2).float().to(device)
        states = partial_decoder_mask_hidden(model, z, layer)
        output[start:stop] = normalize(head(states)).half().cpu()
    return output


@torch.inference_mode()
def materialize_exact_index(
    tokens: torch.Tensor,
    model,
    encode_image,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    output = torch.empty((len(tokens), 512), dtype=torch.float16)
    for start in range(0, len(tokens), batch_size):
        stop = min(start + batch_size, len(tokens))
        z = tokens[start:stop].permute(0, 2, 1).unsqueeze(2).float().to(device)
        reconstruction = model.decode(z, length=None).clamp(0, 1)
        output[start:stop] = normalize(encode_image(reconstruction)).half().cpu()
    return output


@torch.inference_mode()
def search(
    query: torch.Tensor,
    gallery: torch.Tensor,
    top_m: int,
    device: torch.device,
) -> torch.Tensor:
    scores = normalize(query).to(device) @ normalize(gallery).to(device).T
    return torch.topk(scores, min(top_m, gallery.shape[0]), dim=1).indices.cpu()


def add_phase(
    rows: list[dict],
    route: str,
    phase: str,
    args,
    elapsed: float,
    items: int,
    rgb: int,
    clip_calls: int,
    notes: str,
) -> None:
    rows.append(
        {
            "route": route,
            "phase": phase,
            "gallery_size": args.gallery_size,
            "top_M": min(args.top_m, args.gallery_size),
            "batch_size": args.batch_size,
            "wall_time_sec": elapsed,
            "items_processed": items,
            "rgb_generated": rgb,
            "clip_image_calls": clip_calls,
            "index_bytes_per_item": 1024,
            "notes": notes,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure archive activation from resident token tensors to a first ranked result."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(
            "outputs/activation_wallclock"
        ),
    )
    parser.add_argument(
        "--coco_cache",
        type=Path,
        default=Path(
            "outputs/coco_cache"
        ),
    )
    parser.add_argument(
        "--imagenet_cache",
        type=Path,
        default=Path(
            "outputs/imagenet_cache"
        ),
    )
    parser.add_argument(
        "--head",
        type=Path,
        default=Path(
            "weights/ARCHERAttention_layer7_seed0_head.pt"
        ),
    )
    parser.add_argument("--config", default="configs/one-d-piece_s256.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/one-d-piece_s256.bin")
    parser.add_argument("--gallery_size", type=int, default=50000)
    parser.add_argument("--top_m", type=int, default=1000)
    parser.add_argument("--layer", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--query_seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_full", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    gallery, query, token_io_sec = load_gallery_tokens(args)
    config = OmegaConf.load(args.config)
    checkpoint = resolve_checkpoint(config, args.checkpoint)

    def load_components():
        model = load_model(config, checkpoint, device).eval().requires_grad_(False)
        encode_image, _, clip_status = load_clip(device)
        payload = torch.load(args.head, map_location="cpu")
        head = AttentionAccess(int(payload["input_dim"]), int(payload["output_dim"]))
        head.load_state_dict(payload["state_dict"])
        return model, encode_image, head.to(device).eval(), clip_status

    (model, encode_image, head, clip_status), startup_sec = timed(device, load_components)

    # Warm both routes without attributing lazy CUDA initialization to either one.
    warm_tokens = gallery[: args.batch_size]
    _ = materialize_access_index(
        warm_tokens, model, head, args.layer, args.batch_size, device
    )
    _ = materialize_exact_index(
        warm_tokens, model, encode_image, args.batch_size, device
    )
    sync(device)

    phases: list[dict] = []
    access_index, access_build_sec = timed(
        device,
        lambda: materialize_access_index(
            gallery, model, head, args.layer, args.batch_size, device
        ),
    )
    candidates, prefilter_search_sec = timed(
        device,
        lambda: search(query, access_index, args.top_m, device),
    )
    candidate_tokens = gallery[candidates[0]]
    exact_candidates, selective_sec = timed(
        device,
        lambda: materialize_exact_index(
            candidate_tokens, model, encode_image, args.batch_size, device
        ),
    )
    _, rerank_sec = timed(
        device,
        lambda: search(query, exact_candidates, len(exact_candidates), device),
    )
    add_phase(
        phases,
        "ARCHER",
        "access_index",
        args,
        access_build_sec,
        len(gallery),
        0,
        0,
        "partial detokenizer through layer 7 plus trained access head",
    )
    add_phase(
        phases,
        "ARCHER",
        "prefilter_search",
        args,
        prefilter_search_sec,
        len(gallery),
        0,
        0,
        "exact cosine search over the materialized FP16 access index",
    )
    add_phase(
        phases,
        "ARCHER",
        "selective_decode_and_clip",
        args,
        selective_sec,
        len(candidate_tokens),
        len(candidate_tokens),
        len(candidate_tokens),
        "full reconstruction and CLIP encoding for selected candidates",
    )
    add_phase(
        phases,
        "ARCHER",
        "candidate_rerank",
        args,
        rerank_sec,
        len(exact_candidates),
        0,
        0,
        "exact cosine reranking of selected candidates",
    )
    archer_total = access_build_sec + prefilter_search_sec + selective_sec + rerank_sec

    full_total = None
    if not args.skip_full:
        full_index, full_build_sec = timed(
            device,
            lambda: materialize_exact_index(
                gallery, model, encode_image, args.batch_size, device
            ),
        )
        _, full_search_sec = timed(
            device,
            lambda: search(query, full_index, len(full_index), device),
        )
        add_phase(
            phases,
            "FullDecoded",
            "full_decode_and_clip_index",
            args,
            full_build_sec,
            len(gallery),
            len(gallery),
            len(gallery),
            "full reconstruction and CLIP encoding for every gallery item",
        )
        add_phase(
            phases,
            "FullDecoded",
            "full_gallery_search",
            args,
            full_search_sec,
            len(gallery),
            0,
            0,
            "exact cosine search over the materialized FP16 exact index",
        )
        full_total = full_build_sec + full_search_sec

    summary = [
        {
            "route": "ARCHER",
            "gallery_size": len(gallery),
            "top_M": min(args.top_m, len(gallery)),
            "batch_size": args.batch_size,
            "activation_time_sec": archer_total,
            "time_to_first_result_sec": archer_total,
            "relative_to_full": archer_total / full_total if full_total else "",
            "rgb_generated": len(candidate_tokens),
            "clip_image_calls": len(candidate_tokens),
            "shared_token_io_sec": token_io_sec,
            "shared_model_startup_sec": startup_sec,
            "measurement_contract": "resident token tensors to first ranked result; shared token I/O and model startup reported separately",
        }
    ]
    if full_total is not None:
        summary.append(
            {
                "route": "FullDecoded",
                "gallery_size": len(gallery),
                "top_M": "all",
                "batch_size": args.batch_size,
                "activation_time_sec": full_total,
                "time_to_first_result_sec": full_total,
                "relative_to_full": 1.0,
                "rgb_generated": len(gallery),
                "clip_image_calls": len(gallery),
                "shared_token_io_sec": token_io_sec,
                "shared_model_startup_sec": startup_sec,
                "measurement_contract": "resident token tensors to complete exact index and first ranked result; shared token I/O and model startup reported separately",
            }
        )

    write_csv(args.output_dir / "activation_phases.csv", phases, PHASE_COLUMNS)
    write_csv(args.output_dir / "activation_summary.csv", summary, SUMMARY_COLUMNS)
    environment = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cpu": cpu_name(),
        "torch": torch.__version__,
        "device": str(device),
        "config": args.config,
        "checkpoint": str(checkpoint),
        "clip": clip_status,
        "gallery_size": len(gallery),
        "top_M": min(args.top_m, len(gallery)),
        "batch_size": args.batch_size,
        "query_seed": args.query_seed,
        "shared_token_io_sec": token_io_sec,
        "shared_model_startup_sec": startup_sec,
        "notes": [
            "The gallery is COCO Karpathy test images followed by ImageNet distractors, matching Semantic-50k.",
            "The query is one caption selected after a seed-controlled shuffle.",
            "Both routes materialize an FP16 CPU index and perform exact GPU cosine search.",
            "Image source I/O and upstream token encoding are outside the resident-token activation contract.",
        ],
    }
    (args.output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n"
    )
    print(json.dumps({"summary": summary, "environment": environment}, indent=2))


if __name__ == "__main__":
    main()
