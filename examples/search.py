"""Search the example token archive or a local one built from your images."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archer.search import TokenIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="One quoted string per query")
    parser.add_argument("--archive", type=Path, default=ROOT / "examples/gallery.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--shortlist", type=int, default=2)
    args = parser.parse_args()
    rows = json.loads(args.archive.read_text())
    index = TokenIndex([row["codes"] for row in rows], checkpoint=args.checkpoint, device=args.device)
    for query in args.queries:
        before = len(index.exact)
        ranked = index.search(query, args.shortlist)
        print(f'{query}  ({len(index.exact) - before} newly decoded)')
        for rank, (row, score) in enumerate(ranked, start=1):
            print(f'{rank:>2}. {rows[row]["name"]:<28} {score:.4f}')


if __name__ == "__main__":
    main()
