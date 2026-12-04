"""Print retrieval results from the per-seed exports, using sample standard deviations."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def main():
    groups = defaultdict(list)
    with (ROOT / "results/retrieval.csv").open() as source:
        for row in csv.DictReader(source):
            groups[row["gallery"], row["route"], row["M"]].append(row)
    print("Gallery         Route         M       R@1             R@5     R@10    Cand. R")
    for (gallery, route, budget), rows in groups.items():
        seeds = sorted(r["seed"] for r in rows)
        if seeds != ([""] if route in ("Original", "FullDecoded") else ["0", "1", "2"]):
            raise ValueError(f"Unexpected seed coverage for {gallery}, {route}, {budget}")
        r1 = [float(r["R@1"]) for r in rows]
        label = f"{mean(r1):.4f}"
        if len(rows) > 1:
            label += f" ± {stdev(r1):.4f}"
        others = [mean(float(r[k]) for r in rows) for k in ("R@5", "R@10", "candidate_recall")]
        print(f"{gallery:<15} {route:<11} {budget:>5}   {label:<16} " + "  ".join(f"{v:.4f}" for v in others))


if __name__ == "__main__":
    main()
