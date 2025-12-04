from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a JSON with venue contributions per institution using proportional counts. "
            "Each paper contributes a total weight of 1 split across its institutions."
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
        default=Path("institution_venues_proportional.json"),
        help="Where to write the JSON output (default: institution_venues_proportional.json).",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Indentation level for the JSON (default: 2).",
    )
    return parser.parse_args()


def split_institutions(raw_value: object) -> List[str]:
    """Return a list of cleaned institution names, keeping duplicates to preserve author counts."""
    if raw_value is None or pd.isna(raw_value):
        return []
    cleaned: List[str] = []
    for piece in str(raw_value).split(";"):
        name = piece.strip(" ;,\t")
        if name:
            cleaned.append(name)
    return cleaned


def count_by_institution(csv_paths: Iterable[Path]) -> Dict[str, Dict[str, float]]:
    """
    Count venue contributions per institution using proportional weights.
    A paper contributes 1.0 split among its institutions according to their
    author counts. Papers are identified by their 'id' (or fallback fields)
    plus the CSV filename to avoid cross-file collisions.
    """
    counts: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    seen_papers: Set[Tuple[str, str]] = set()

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
            if (csv_path.name, raw_paper_id) in seen_papers:
                continue
            seen_papers.add((csv_path.name, raw_paper_id))

            distribution = Counter(institutions)
            total_authors = sum(distribution.values())
            if total_authors == 0:
                continue

            for inst, author_count in distribution.items():
                share = author_count / total_authors
                counts[inst][venue] += share

    normalized: Dict[str, Dict[str, float]] = {}
    for inst, venues in sorted(counts.items(), key=lambda kv: kv[0].lower()):
        normalized[inst] = {
            name: venues[name] for name in sorted(venues.keys(), key=lambda s: s.lower())
        }
    return normalized


def build_records(counts: Dict[str, Dict[str, float]]) -> List[dict]:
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
