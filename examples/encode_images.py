"""Create a small searchable archive from a directory of photographs."""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archer.search import load_tokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    files = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not files:
        parser.error("No supported photos found in the input directory")
    model = load_tokenizer(args.device, args.checkpoint)
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(256), transforms.ToTensor(),
    ])
    rows = []
    for path in files:
        with Image.open(path) as image:
            x = transform(image.convert("RGB")).unsqueeze(0).to(args.device)
        _, output = model.encode(x)
        rows.append({"name": path.relative_to(args.images).as_posix(),
                     "codes": output["min_encoding_indices"].flatten().tolist()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows) + "\n")
    print(f"Saved {len(rows)} streams to {args.output}")


if __name__ == "__main__":
    main()
