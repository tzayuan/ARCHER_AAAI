"""Evaluate the released COCO heads on the Karpathy test split."""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archer.heads import load_head
from scripts.eval_coco_karpathy_token_archive import full_metrics, predict, selective_metrics, split_payload


def run(cache, heads, device):
    def load(name):
        return torch.load(cache / name, map_location="cpu", weights_only=True)

    records = json.loads((cache / "records.json").read_text())
    captions = json.loads((cache / "captions.json").read_text())
    gallery, queries, positives = split_payload(records, captions, "test")
    if len(gallery) != 5000 or len(queries) != 25010:
        raise ValueError("Expected the 5,000-image, 25,010-caption Karpathy test split")
    query = load("text_clip.pt")[queries].float()
    endpoint = load("decoded_clip.pt")[gallery].float()
    full, top1 = full_metrics(query, endpoint, positives, 128)
    yield dict(route="FullDecodedCLIP", seed="", top_M="all", **full, candidate_positive_recall_at_M=1.0)
    for route, source, prefix in [
        ("ARCHERAttention", "prepixel_layer_7.pt", "ARCHERAttention_layer7"),
        ("RawTokenParamMatched", "token_full.pt", "RawTokenParamMatched"),
    ]:
        sequence = load(source)
        for seed in range(3):
            head = load_head(heads / f"{prefix}_seed{seed}_head.pt").to(device)
            access = predict(head, sequence, 128, device).half()[gallery]
            scores = selective_metrics(query, access, endpoint, positives, top1, [200, 500, 1000], 128)
            for budget in [200, 500]:
                yield dict(route=route, seed=seed, top_M=budget, **scores[budget])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=Path, default=Path("outputs/coco_cache"))
    parser.add_argument("--head_dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--output", type=Path, default=Path("outputs/coco_heads.csv"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = list(run(args.cache_dir, args.head_dir, args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
