from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from archer.heads import AttentionAccess, MeanAccess, ParameterMatchedTokenAccess


SUMMARY_COLUMNS = [
    "protocol",
    "split",
    "route",
    "route_family",
    "layer",
    "top_M",
    "R@1",
    "R@5",
    "R@10",
    "median_rank",
    "candidate_positive_recall_at_M",
    "candidate_full_top1_recall_at_M",
    "decode_fraction",
    "head_params",
    "train_cosine",
    "dev_cosine",
    "seed",
    "notes",
]


def parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def write_csv(path: Path, rows: Iterable[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize(value: torch.Tensor) -> torch.Tensor:
    return F.normalize(value.float(), dim=-1)


def predict(model: nn.Module, sequence: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(sequence), batch_size):
            parts.append(normalize(model(sequence[start : start + batch_size].float().to(device))).cpu())
    return torch.cat(parts)


def train_head(
    sequence: torch.Tensor,
    target: torch.Tensor,
    train_idx: torch.Tensor,
    dev_idx: torch.Tensor,
    factory: Callable[[], nn.Module],
    args,
    seed: int,
    device: torch.device,
) -> dict:
    seed_everything(seed)
    model = factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    target = normalize(target)
    best_state = None
    best_dev = -math.inf
    stale = 0
    for _epoch in range(args.epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            prediction = normalize(model(sequence[index].float().to(device)))
            truth = target[index].to(device)
            cosine_loss = 1.0 - (prediction * truth).sum(dim=-1).mean()
            logits = prediction @ truth.T / args.temperature
            labels = torch.arange(len(index), device=device)
            contrastive_loss = F.cross_entropy(logits, labels)
            loss = cosine_loss + args.contrastive_weight * contrastive_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        dev_prediction = predict(model, sequence[dev_idx], args.batch_size, device)
        dev_cosine = float((dev_prediction * target[dev_idx]).sum(dim=-1).mean())
        if dev_cosine > best_dev + 1e-5:
            best_dev = dev_cosine
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Head training did not produce a checkpoint")
    model.load_state_dict(best_state)
    prediction = predict(model, sequence, args.batch_size, device)
    return {
        "prediction": prediction.half(),
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "train_cosine": float((prediction[train_idx] * target[train_idx]).sum(dim=-1).mean()),
        "dev_cosine": float((prediction[dev_idx] * target[dev_idx]).sum(dim=-1).mean()),
        "state_dict": {name: value.detach().cpu().clone() for name, value in best_state.items()},
    }


def ridge_token_stats(
    sequence: torch.Tensor,
    target: torch.Tensor,
    train_idx: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    stats = torch.cat([sequence.float().mean(dim=1), sequence.float().std(dim=1)], dim=-1)
    stats = torch.cat([stats, torch.ones(len(stats), 1)], dim=-1)
    x = stats[train_idx].double()
    y = normalize(target[train_idx]).double()
    identity = torch.eye(x.shape[1], dtype=torch.double)
    identity[-1, -1] = 0
    weights = torch.linalg.solve(x.T @ x + ridge * identity, x.T @ y)
    return normalize((stats.double() @ weights).float()).half()


def rank_metrics(ranks: Sequence[int]) -> dict:
    values = np.asarray(ranks, dtype=np.int64)
    return {
        "R@1": float((values <= 1).mean()),
        "R@5": float((values <= 5).mean()),
        "R@10": float((values <= 10).mean()),
        "median_rank": float(np.median(values)),
    }


def full_metrics(
    queries: torch.Tensor,
    gallery: torch.Tensor,
    positives: Sequence[int],
    chunk_size: int,
) -> tuple[dict, list[int]]:
    queries = normalize(queries)
    gallery = normalize(gallery)
    positives_tensor = torch.tensor(positives, dtype=torch.long, device=queries.device)
    ranks: list[int] = []
    top1: list[int] = []
    for start in range(0, len(queries), chunk_size):
        end = min(start + chunk_size, len(queries))
        similarities = queries[start:end] @ gallery.T
        positive_scores = similarities[torch.arange(end - start), positives_tensor[start:end]]
        ranks.extend(((similarities > positive_scores[:, None]).sum(dim=1) + 1).tolist())
        top1.extend(similarities.argmax(dim=1).tolist())
    return rank_metrics(ranks), [int(value) for value in top1]


def selective_metrics(
    queries: torch.Tensor,
    prefilter: torch.Tensor,
    endpoint: torch.Tensor,
    positives: Sequence[int],
    endpoint_top1: Sequence[int],
    top_ms: Sequence[int],
    chunk_size: int,
) -> dict[int, dict]:
    queries = normalize(queries)
    prefilter = normalize(prefilter)
    endpoint = normalize(endpoint)
    positive_tensor = torch.tensor(positives, dtype=torch.long, device=queries.device)
    endpoint_top1_tensor = torch.tensor(endpoint_top1, dtype=torch.long, device=queries.device)
    maximum = min(max(top_ms), len(endpoint))
    accum = {m: {"ranks": [], "positive": [], "top1": []} for m in top_ms}
    for start in range(0, len(queries), chunk_size):
        end = min(start + chunk_size, len(queries))
        query = queries[start:end]
        candidates = torch.topk(query @ prefilter.T, maximum, dim=1).indices
        endpoint_scores = (query[:, None, :] * endpoint[candidates]).sum(dim=-1)
        positives_slice = positive_tensor[start:end]
        positive_scores = (query * endpoint[positives_slice]).sum(dim=-1)
        for m in top_ms:
            selected = candidates[:, :m]
            hit = (selected == positives_slice[:, None]).any(dim=1)
            top1_hit = (selected == endpoint_top1_tensor[start:end, None]).any(dim=1)
            rank = (endpoint_scores[:, :m] > positive_scores[:, None]).sum(dim=1) + 1
            rank = torch.where(hit, rank, torch.full_like(rank, m + 1))
            accum[m]["ranks"].extend(rank.tolist())
            accum[m]["positive"].extend(hit.float().tolist())
            accum[m]["top1"].extend(top1_hit.float().tolist())
    return {
        m: {
            **rank_metrics(values["ranks"]),
            "candidate_positive_recall_at_M": float(np.mean(values["positive"])),
            "candidate_full_top1_recall_at_M": float(np.mean(values["top1"])),
        }
        for m, values in accum.items()
    }


def split_payload(records: list[dict], captions: list[dict], split: str) -> tuple[list[int], list[int], list[int]]:
    gallery = [index for index, record in enumerate(records) if record["split"] == split]
    gallery_set = set(gallery)
    gallery_position = {global_index: local_index for local_index, global_index in enumerate(gallery)}
    caption_indices = [
        index for index, row in enumerate(captions)
        if row["split"] == split and int(row["image_index"]) in gallery_set
    ]
    positives = [gallery_position[int(captions[index]["image_index"])] for index in caption_indices]
    return gallery, caption_indices, positives


def add_rows(
    rows: list[dict],
    split: str,
    route: str,
    family: str,
    layer: str | int,
    features: torch.Tensor,
    endpoint: torch.Tensor,
    text: torch.Tensor,
    records: list[dict],
    captions: list[dict],
    top_ms: Sequence[int],
    head: dict,
    seed: int,
    chunk_size: int,
    notes: str,
) -> float:
    gallery, caption_indices, positives = split_payload(records, captions, split)
    query = text[caption_indices]
    endpoint_gallery = endpoint[gallery]
    full, endpoint_top1 = full_metrics(query, endpoint_gallery, positives, chunk_size)
    metrics = selective_metrics(query, features[gallery], endpoint_gallery, positives, endpoint_top1, top_ms, chunk_size)
    for top_m, values in metrics.items():
        rows.append(
            {
                "protocol": "coco_karpathy_5k" if split == "test" else "coco_karpathy_dev",
                "split": split,
                "route": route,
                "route_family": family,
                "layer": layer,
                "top_M": top_m,
                **values,
                "decode_fraction": top_m / len(gallery),
                "head_params": head.get("params", 0),
                "train_cosine": head.get("train_cosine", ""),
                "dev_cosine": head.get("dev_cosine", ""),
                "seed": seed,
                "notes": notes,
            }
        )
    return float(metrics[min(top_ms)]["R@1"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, default=Path("outputs/coco_cache"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/coco_main"))
    parser.add_argument("--layers", default="3,5,7")
    parser.add_argument("--top_m", default="50,100,200,500,1000")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--contrastive_weight", type=float, default=0.0)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--reuse_predictions", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layers = parse_ints(args.layers)
    top_ms = parse_ints(args.top_m)
    seeds = parse_ints(args.seeds)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    records = json.loads((args.cache_dir / "records.json").read_text())
    captions = json.loads((args.cache_dir / "captions.json").read_text())
    token = torch.load(args.cache_dir / "token_full.pt", map_location="cpu")
    original = torch.load(args.cache_dir / "original_clip.pt", map_location="cpu").float()
    endpoint = torch.load(args.cache_dir / "decoded_clip.pt", map_location="cpu").float()
    text = torch.load(args.cache_dir / "text_clip.pt", map_location="cpu").float()
    train_idx = torch.tensor([i for i, row in enumerate(records) if row["split"] == "train"], dtype=torch.long)
    dev_idx = torch.tensor([i for i, row in enumerate(records) if row["split"] == "dev"], dtype=torch.long)
    test_gallery, test_caption_indices, test_positives = split_payload(records, captions, "test")
    test_query = text[test_caption_indices]

    rows: list[dict] = []
    full, _ = full_metrics(test_query, endpoint[test_gallery], test_positives, args.chunk_size)
    upper, _ = full_metrics(test_query, original[test_gallery], test_positives, args.chunk_size)
    for route, metrics, notes in (
        ("FullDecodedCLIP", full, "all test images reconstructed and encoded"),
        ("OriginalCLIP", upper, "static original-RGB upper boundary"),
    ):
        rows.append(
            {
                "protocol": "coco_karpathy_5k",
                "split": "test",
                "route": route,
                "route_family": "full_gallery",
                "layer": "",
                "top_M": "all",
                **metrics,
                "candidate_positive_recall_at_M": 1.0,
                "candidate_full_top1_recall_at_M": 1.0,
                "decode_fraction": 1.0 if route == "FullDecodedCLIP" else 0.0,
                "seed": "",
                "notes": notes,
            }
        )

    ridge_prediction = ridge_token_stats(token, original, train_idx, args.ridge)
    ridge_head = {"params": int((token.shape[-1] * 2 + 1) * original.shape[-1])}
    add_rows(rows, "test", "TokenPrefixStatsRidge", "raw_token", "", ridge_prediction, endpoint, text, records, captions, top_ms, ridge_head, 0, args.chunk_size, "ridge fitted on Karpathy-train images only")

    selection_rows: list[dict] = []
    for seed in seeds:
        raw_head = train_head(
            token,
            original,
            train_idx,
            dev_idx,
            lambda: ParameterMatchedTokenAccess(token.shape[-1], 512, original.shape[-1]),
            args,
            seed,
            device,
        )
        torch.save(
            {
                "route": "RawTokenParamMatched",
                "seed": seed,
                "input_dim": int(token.shape[-1]),
                "width": 512,
                "output_dim": int(original.shape[-1]),
                "state_dict": raw_head["state_dict"],
            },
            args.output_dir / f"RawTokenParamMatched_seed{seed}_head.pt",
        )
        add_rows(rows, "test", "RawTokenParamMatched", "raw_token", "", raw_head["prediction"], endpoint, text, records, captions, top_ms, raw_head, seed, args.chunk_size, "parameter-matched raw-token readout")

        candidates: list[tuple[int, str, dict, float]] = []
        for layer in layers:
            state = torch.load(args.cache_dir / f"prepixel_layer_{layer}.pt", map_location="cpu")
            for route, family, factory in (
                ("StateMeanLinear", "access_state_control", lambda dim=state.shape[-1]: MeanAccess(dim, original.shape[-1])),
                ("ARCHERAttention", "prepixel_access", lambda dim=state.shape[-1]: AttentionAccess(dim, original.shape[-1])),
            ):
                prediction_path = args.output_dir / f"{route}_layer{layer}_seed{seed}.pt"
                if args.reuse_predictions and prediction_path.exists():
                    prediction = torch.load(prediction_path, map_location="cpu")
                    target = normalize(original)
                    head = {
                        "prediction": prediction,
                        "params": sum(parameter.numel() for parameter in factory().parameters()),
                        "train_cosine": float((normalize(prediction[train_idx]) * target[train_idx]).sum(dim=-1).mean()),
                        "dev_cosine": float((normalize(prediction[dev_idx]) * target[dev_idx]).sum(dim=-1).mean()),
                    }
                else:
                    head = train_head(state, original, train_idx, dev_idx, factory, args, seed, device)
                before = len(rows)
                add_rows(rows, "dev", route, family, layer, head["prediction"], endpoint, text, records, captions, top_ms, head, seed, args.chunk_size, "dev-only layer selection")
                dev_row = next(row for row in rows[before:] if row["top_M"] == min(top_ms))
                candidates.append((layer, route, head, float(dev_row["R@1"])))
                torch.save(head["prediction"], prediction_path)
                if "state_dict" in head:
                    torch.save(
                        {
                            "route": route,
                            "layer": layer,
                            "seed": seed,
                            "input_dim": int(state.shape[-1]),
                            "output_dim": int(original.shape[-1]),
                            "state_dict": head["state_dict"],
                        },
                        args.output_dir / f"{route}_layer{layer}_seed{seed}_head.pt",
                    )
        selected: dict[str, tuple[int, str, dict, float]] = {}
        for route in ("StateMeanLinear", "ARCHERAttention"):
            selected[route] = max((item for item in candidates if item[1] == route), key=lambda item: item[3])
            best_layer, best_route, best_head, _best_dev_r1 = selected[route]
            family = "prepixel_access" if route == "ARCHERAttention" else "access_state_control"
            add_rows(rows, "test", best_route, family, best_layer, best_head["prediction"], endpoint, text, records, captions, top_ms, best_head, seed, args.chunk_size, "layer selected on Karpathy dev captions")
        best_layer, _best_route, _best_head, best_dev_r1 = selected["ARCHERAttention"]
        selection_rows.extend(
            {
                "seed": seed,
                "route": route,
                "layer": layer,
                "dev_R@1_at_min_M": dev_r1,
                "selected": selected[route][0] == layer,
            }
            for layer, route, _head, dev_r1 in candidates
        )
        print(f"[karpathy-eval] seed={seed} selected_layer={best_layer} dev_R1={best_dev_r1:.4f}", flush=True)

    write_csv(args.output_dir / "standard_retrieval_summary.csv", rows, SUMMARY_COLUMNS)
    write_csv(args.output_dir / "layer_selection.csv", selection_rows, ["seed", "route", "layer", "dev_R@1_at_min_M", "selected"])
    test_archer = [row for row in rows if row["split"] == "test" and row["route"] == "ARCHERAttention"]
    test_raw = [row for row in rows if row["split"] == "test" and row["route"] == "RawTokenParamMatched"]
    report = [
        "# Standard COCO Karpathy Token-Archive Retrieval",
        "",
        f"- Test gallery: {len(test_gallery)} images; text queries: {len(test_caption_indices)} captions.",
        f"- FullDecodedCLIP R@1/R@5/R@10: {full['R@1']:.4f}/{full['R@5']:.4f}/{full['R@10']:.4f}.",
        f"- OriginalCLIP R@1/R@5/R@10: {upper['R@1']:.4f}/{upper['R@5']:.4f}/{upper['R@10']:.4f}.",
        "- Heads fit Karpathy-train images only; dev captions select the decoder layer; test captions are read only for final retrieval.",
        f"- ARCHER test rows: {len(test_archer)}; parameter-matched raw-token rows: {len(test_raw)}.",
        "- This protocol replaces the earlier internal val2017 query split for standards-facing claims.",
    ]
    (args.output_dir / "analysis_standard_retrieval.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
