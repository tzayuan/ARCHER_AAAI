"""Project all natural-gallery streams with the frozen COCO heads."""
import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archer.common import load_model, partial_decoder_mask_hidden
from archer.heads import load_head
from archer.imagenet import gallery_id


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet_cache", type=Path, default=Path("outputs/imagenet_cache"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/one-d-piece_s256.bin"))
    parser.add_argument("--head_dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/imagenet_access_50k"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    digest = gallery_id(json.loads((args.imagenet_cache / "records.json").read_text()))
    tokens = torch.load(args.imagenet_cache / "token_full.pt", map_location="cpu", weights_only=True)
    if tokens.shape != (50000, 256, 12):
        raise ValueError("Expected 50,000 complete One-D-Piece-S-256 streams")
    config = OmegaConf.load(ROOT / "configs/one-d-piece_s256.yaml")
    model = load_model(config, args.checkpoint, torch.device(args.device)).eval()
    heads = {}
    for seed in range(3):
        for route, prefix in [("access", "ARCHERAttention_layer7"), ("raw_token", "RawTokenParamMatched")]:
            heads[route, seed] = load_head(args.head_dir / f"{prefix}_seed{seed}_head.pt").to(args.device)
    parts = {key: [] for key in heads}
    for seq in tokens.split(32):
        seq = seq.float().to(args.device)
        state = partial_decoder_mask_hidden(model, seq.transpose(1, 2).unsqueeze(2), 7)
        for key, head in heads.items():
            prediction = head(state if key[0] == "access" else seq)
            parts[key].append(normalize(prediction.float(), dim=-1).half().cpu())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    marker = args.output_dir / "gallery.sha256"
    marker.unlink(missing_ok=True)
    for (route, seed), batches in parts.items():
        torch.save(torch.cat(batches), args.output_dir / f"imagenet_{route}_seed{seed}.pt")
    marker.write_text(digest + "\n")


if __name__ == "__main__":
    main()
