"""Build the frozen 50k ImageNet archive used by the scaling evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archer.common import (  # noqa: E402
    load_clip,
    load_model,
    resolve_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenet_val", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/imagenet_cache"))
    parser.add_argument("--config", type=Path, default=Path("configs/one-d-piece_s256.yaml"))
    parser.add_argument("--checkpoint", default="checkpoints/one-d-piece_s256.bin")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    config = OmegaConf.load(args.config)
    config.model.vq_model.finetune_decoder = True
    checkpoint = resolve_checkpoint(config, args.checkpoint)
    model = load_model(config, checkpoint, device).eval().requires_grad_(False)
    encode_image, _, clip_name = load_clip(device)

    crop = int(config.dataset.preprocessing.crop_size)
    transform = transforms.Compose(
        [
            transforms.Resize(crop, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
        ]
    )
    dataset = datasets.ImageFolder(args.imagenet_val, transform=transform)
    if len(dataset) != 50000 or len(dataset.classes) != 1000:
        raise ValueError(
            "Expected ImageNet-1k validation arranged as 1,000 class folders and 50,000 images."
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    tokens, original, decoded = [], [], []
    with torch.no_grad():
        for batch_index, (images, _labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            z_quantized, _ = model.encode(images)
            tokens.append(z_quantized.squeeze(2).permute(0, 2, 1).cpu().half())
            original.append(encode_image(images).cpu().half())
            decoded.append(encode_image(model.decode(z_quantized).clamp(0, 1)).cpu().half())
            if (batch_index + 1) % 100 == 0:
                print(f"[cache] batches={batch_index + 1}/{len(loader)}", flush=True)

    torch.save(torch.cat(tokens), args.output_dir / "token_full.pt")
    torch.save(torch.cat(original), args.output_dir / "original_clip.pt")
    torch.save(torch.cat(decoded), args.output_dir / "decoded_clip.pt")
    records = [
        {
            "image_id": Path(path).relative_to(args.imagenet_val).as_posix(),
            "filename": str(Path(path).relative_to(args.imagenet_val)),
            "label": int(label),
        }
        for path, label in dataset.samples
    ]
    (args.output_dir / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    metadata = {
        "dataset": "ImageNet-1k validation",
        "num_images": len(records),
        "num_classes": len(dataset.classes),
        "K": 256,
        "clip": clip_name,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[done] {args.output_dir}")


if __name__ == "__main__":
    main()
