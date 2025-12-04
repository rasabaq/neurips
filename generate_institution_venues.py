from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a JSON with venue counts per institution. "
            "Each institution is counted once per paper even if it appears multiple times."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="CSV files with at least the columns 'venue' and 'institutions'.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("institution_venues.json"),
        help="Where to write the JSON output (default: institution_venues.json).",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Indentation level for the JSON (default: 2).",
    )
    return parser.parse_args()


def split_institutions(raw_value: object) -> Set[str]:
    """Return a set of cleaned institution names from the CSV cell."""
    if raw_value is None or pd.isna(raw_value):
        return set()
    cleaned: Set[str] = set()
    for piece in str(raw_value).split(";"):
        name = piece.strip(" ;,\t")
        if name:
            cleaned.add(name)
    return cleaned


def count_by_institution(csv_paths: Iterable[Path]) -> Dict[str, Dict[str, int]]:
    """
    Count venues per institution, ensuring each institution is counted once per paper.
    A paper is identified by its 'id' column when present; the CSV filename is added
    to avoid cross-file collisions.
    """
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen_pairs: Set[Tuple[str, str]] = set()

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        for idx, row in enumerate(df.itertuples(index=False), start=1):
            venue = getattr(row, "venue", "")
            if not isinstance(venue, str):
                continue
            venue = venue.strip()
            if not venue:
                continue

            institutions = split_institutions(getattr(row, "institutions", None))
            if not institutions:
                continue

            raw_paper_id = (
                getattr(row, "id", None)
                or getattr(row, "forum", None)
                or getattr(row, "number", None)
                or f"row-{idx}"
            )
            paper_key = f"{csv_path.name}:{raw_paper_id}"

            for inst in institutions:
                pair = (paper_key, inst)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                counts[inst][venue] += 1

    normalized: Dict[str, Dict[str, int]] = {}
    for inst, venues in sorted(counts.items(), key=lambda kv: kv[0].lower()):
        normalized[inst] = {
            name: venues[name] for name in sorted(venues.keys(), key=lambda s: s.lower())
        }
    return normalized


def build_records(counts: Dict[str, Dict[str, int]]) -> List[dict]:
    """Transform the nested dict into the requested list-of-objects format."""
    return [{"name": inst, "venues": venues} for inst, venues in counts.items()]


def main() -> None:
    args = parse_args()
    counts = count_by_institution(args.inputs)
    records = build_records(counts)

    body = json.dumps(records, ensure_ascii=False, indent=args.indent)
    args.output.write_text(body + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} institutions to {args.output}")


if __name__ == "__main__":
    main()
