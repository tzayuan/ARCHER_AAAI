import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archer.imagenet import gallery_id
from archer.common import load_clip  # noqa: E402


COLUMNS = [
    "protocol",
    "route",
    "top_M",
    "gallery_size",
    "query_size",
    "positives_per_query",
    "R@1",
    "R@5",
    "R@10",
    "median_first_positive_rank",
    "candidate_positive_recall_at_M",
    "candidate_full_top1_recall_at_M",
    "decoded_fraction",
    "seed",
    "notes",
]

AGG_COLUMNS = [
    "protocol",
    "route",
    "top_M",
    "gallery_size",
    "query_size",
    "R@1_mean",
    "R@1_std",
    "R@5_mean",
    "R@5_std",
    "R@10_mean",
    "R@10_std",
    "candidate_recall_mean",
    "candidate_recall_std",
    "decoded_fraction",
    "num_seeds",
]


def write_csv(path: Path, rows: Iterable[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def normalize(value: torch.Tensor) -> torch.Tensor:
    return F.normalize(value.float(), dim=-1)


@torch.inference_mode()
def ranked_indices(
    query: torch.Tensor,
    gallery: torch.Tensor,
    max_rank: int,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    gallery_device = normalize(gallery).to(device)
    parts = []
    for start in range(0, len(query), chunk_size):
        q = normalize(query[start : start + chunk_size]).to(device)
        scores = q @ gallery_device.T
        parts.append(
            torch.topk(scores, min(max_rank, gallery.shape[0]), dim=1).indices.cpu()
        )
    return torch.cat(parts, dim=0)


def metrics_from_ranked(
    ranked: torch.Tensor,
    labels: torch.Tensor,
    query_labels: torch.Tensor,
) -> dict:
    ranked_labels = labels[ranked]
    positive = ranked_labels.eq(query_labels[:, None])
    any_positive = positive.any(dim=1)
    first = torch.where(
        any_positive,
        positive.float().argmax(dim=1) + 1,
        torch.full((len(positive),), ranked.shape[1] + 1, dtype=torch.long),
    )
    return {
        "R@1": float(positive[:, :1].any(dim=1).float().mean().item()),
        "R@5": float(positive[:, :5].any(dim=1).float().mean().item()),
        "R@10": float(positive[:, :10].any(dim=1).float().mean().item()),
        "median_first_positive_rank": float(first.float().median().item()),
    }


def append_static(
    rows: list[dict],
    route: str,
    ranked: torch.Tensor,
    labels: torch.Tensor,
    query_labels: torch.Tensor,
    notes: str,
) -> torch.Tensor:
    values = metrics_from_ranked(ranked, labels, query_labels)
    rows.append(
        {
            "protocol": "imagenet_val_50k_class_text_to_image",
            "route": route,
            "top_M": "all",
            "gallery_size": len(labels),
            "query_size": len(query_labels),
            "positives_per_query": int((labels == query_labels[0]).sum().item()),
            **values,
            "candidate_positive_recall_at_M": 1.0,
            "candidate_full_top1_recall_at_M": 1.0,
            "decoded_fraction": 1.0,
            "seed": "",
            "notes": notes,
        }
    )
    return ranked[:, 0]


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["seed"] == "":
            continue
        groups.setdefault((row["route"], str(row["top_M"])), []).append(row)
    output = []
    for (route, top_m), group in groups.items():
        values = {}
        for key, out_name in [
            ("R@1", "R@1"),
            ("R@5", "R@5"),
            ("R@10", "R@10"),
            ("candidate_positive_recall_at_M", "candidate_recall"),
        ]:
            array = np.asarray([float(row[key]) for row in group], dtype=np.float64)
            values[f"{out_name}_mean"] = float(array.mean())
            values[f"{out_name}_std"] = (
                float(array.std(ddof=1)) if len(array) > 1 else 0.0
            )
        output.append(
            {
                "protocol": group[0]["protocol"],
                "route": route,
                "top_M": top_m,
                "gallery_size": group[0]["gallery_size"],
                "query_size": group[0]["query_size"],
                **values,
                "decoded_fraction": group[0]["decoded_fraction"],
                "num_seeds": len(group),
            }
        )
    return sorted(
        output,
        key=lambda row: (
            row["route"],
            int(row["top_M"]) if str(row["top_M"]).isdigit() else 10**9,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--imagenet_cache",
        type=Path,
        default=Path(
            "outputs/imagenet_cache"
        ),
    )
    parser.add_argument(
        "--access_dir",
        type=Path,
        default=Path(
            "outputs/imagenet_access_50k"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(
            "outputs/imagenet_class_text"
        ),
    )
    parser.add_argument("--top_m", default="200,500,1000,5000")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--query_chunk_size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    top_ms = parse_ints(args.top_m)
    seeds = parse_ints(args.seeds)
    max_m = max(top_ms)

    from torchvision.models import ResNet50_Weights

    categories = list(ResNet50_Weights.IMAGENET1K_V2.meta["categories"])
    records = json.loads((args.imagenet_cache / "records.json").read_text())
    marker = args.access_dir / "gallery.sha256"
    if not marker.is_file() or marker.read_text().strip() != gallery_id(records):
        raise ValueError("Build access vectors for this complete gallery with build_imagenet_access.py")
    labels = torch.tensor([int(row["label"]) for row in records], dtype=torch.long)
    if len(categories) != 1000 or sorted(labels.unique().tolist()) != list(range(1000)):
        raise ValueError("ImageNet category metadata and cached labels are inconsistent.")
    counts = torch.bincount(labels, minlength=1000)
    if counts.min() != counts.max():
        raise ValueError("This protocol expects a class-balanced ImageNet validation set.")

    decoded = torch.load(args.imagenet_cache / "decoded_clip.pt", map_location="cpu")
    original = torch.load(args.imagenet_cache / "original_clip.pt", map_location="cpu")
    if decoded.shape != (50000, 512) or original.shape != decoded.shape:
        raise ValueError("Expected two aligned 50,000 × 512 endpoint matrices")
    _, encode_text, clip_status = load_clip(device)
    prompts = [f"a photo of a {name}" for name in categories]
    queries = encode_text(prompts)
    query_labels = torch.arange(1000, dtype=torch.long)

    rows: list[dict] = []
    full_ranked = ranked_indices(
        queries, decoded, max_m, device, args.query_chunk_size
    )
    full_top1 = append_static(
        rows,
        "FullDecodedCLIP",
        full_ranked,
        labels,
        query_labels,
        "all 50k streams reconstructed and encoded before class-text retrieval",
    )
    original_ranked = ranked_indices(
        queries, original, max_m, device, args.query_chunk_size
    )
    append_static(
        rows,
        "OriginalCLIP",
        original_ranked,
        labels,
        query_labels,
        "original-RGB upper boundary with a prepaid full-gallery image index",
    )

    for seed in seeds:
        routes = {
            "RawTokenMatched": torch.load(
                args.access_dir / f"imagenet_raw_token_seed{seed}.pt",
                map_location="cpu",
            ),
            "ARCHER": torch.load(
                args.access_dir / f"imagenet_access_seed{seed}.pt",
                map_location="cpu",
            ),
        }
        for route, access in routes.items():
            if access.shape != decoded.shape:
                raise ValueError(f"Incomplete {route} gallery for seed {seed}")
            candidates = ranked_indices(
                queries, access, max_m, device, args.query_chunk_size
            )
            for top_m in top_ms:
                selected = candidates[:, :top_m]
                candidate_positive = labels[selected].eq(query_labels[:, None]).any(dim=1)
                full_top1_retained = selected.eq(full_top1[:, None]).any(dim=1)
                reranked_parts = []
                for start in range(0, len(queries), args.query_chunk_size):
                    stop = min(start + args.query_chunk_size, len(queries))
                    q = normalize(queries[start:stop]).to(device)
                    candidate_index_cpu = selected[start:stop]
                    candidate_features = normalize(decoded[candidate_index_cpu]).to(device)
                    candidate_index = candidate_index_cpu.to(device)
                    scores = torch.einsum("bd,bmd->bm", q, candidate_features)
                    order = torch.argsort(scores, dim=1, descending=True)
                    reranked_parts.append(
                        torch.gather(candidate_index, 1, order).cpu()
                    )
                reranked = torch.cat(reranked_parts, dim=0)
                values = metrics_from_ranked(reranked, labels, query_labels)
                rows.append(
                    {
                        "protocol": "imagenet_val_50k_class_text_to_image",
                        "route": route,
                        "top_M": top_m,
                        "gallery_size": len(labels),
                        "query_size": len(query_labels),
                        "positives_per_query": int(counts[0].item()),
                        **values,
                        "candidate_positive_recall_at_M": float(
                            candidate_positive.float().mean().item()
                        ),
                        "candidate_full_top1_recall_at_M": float(
                            full_top1_retained.float().mean().item()
                        ),
                        "decoded_fraction": top_m / len(labels),
                        "seed": seed,
                        "notes": "COCO-trained image-only head; no ImageNet image, label, or class text used for fitting",
                    }
                )
            print(f"[class-text] route={route} seed={seed}", flush=True)

    aggregate_rows = aggregate(rows)
    write_csv(args.output_dir / "imagenet_class_text_summary.csv", rows, COLUMNS)
    write_csv(
        args.output_dir / "imagenet_class_text_aggregate.csv",
        aggregate_rows,
        AGG_COLUMNS,
    )
    report = [
        "# ImageNet-50k Class-Text Retrieval",
        "",
        "This is a natural-gallery semantic transfer protocol. The gallery is the complete balanced ImageNet-1k validation set (50 images per class). The 1,000 text queries use the template `a photo of a {class}`; any image from the queried class is positive.",
        "",
        "The ARCHER and raw-token heads are trained only on COCO images with image-feature supervision. ImageNet labels and class text are used only for evaluation. FullDecoded and OriginalCLIP are deterministic boundaries.",
        "",
        f"CLIP implementation: {clip_status}.",
        "",
        "This protocol complements rather than replaces COCO caption retrieval: class names test natural-gallery semantic transfer at 50k scale, while COCO captions test richer instance-level language.",
    ]
    (args.output_dir / "analysis_imagenet_class_text.md").write_text(
        "\n".join(report) + "\n"
    )
    print(json.dumps(aggregate_rows, indent=2))


if __name__ == "__main__":
    main()
