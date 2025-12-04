"""
Variant of process_institutions.py that keeps authors with missing country by
assigning the fallback value "Unknown".
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PAPERS_PATH = BASE_DIR / "2025/neurips_2025_papers.csv"
AUTHORS_PATH = BASE_DIR / "lala_v11.csv"
OUTPUT_PAPERS_PATH = (
    BASE_DIR / "2025/neurips_2025_papers_with_institutions_v4.csv"
)
VIZ_DATA_PATH = BASE_DIR / "viz_data_unknown_country.js"


InstitutionEntry = Tuple[str, str]
InstitutionCounterKey = Tuple[str, str, str]


def _clean_str(value: str, fallback: str) -> str:
    """Normalize string values and provide the fallback for missing entries."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lower() != "nan":
            return stripped
    return fallback


def load_author_institutions() -> Dict[str, Set[InstitutionEntry]]:
    """Return a mapping from author id to the set of (institution, country)."""
    authors_df = pd.read_csv(AUTHORS_PATH)
    mapping: Dict[str, Set[InstitutionEntry]] = {}

    for row in authors_df.itertuples(index=False):
        author_id = getattr(row, "authorid", None)
        if not isinstance(author_id, str):
            continue

        institution = _clean_str(getattr(row, "institution_merged", ""), "")
        country = _clean_str(getattr(row, "country", ""), "Unknown")

        # Keep rows even if country is missing (falls back to "Unknown"),
        # but still skip if institution is missing.
        if not institution:
            continue

        mapping.setdefault(author_id.strip(), set()).add((institution, country))

    return mapping


def parse_author_ids(raw_ids: str) -> List[str]:
    """Split and normalize the semi-colon separated author ids."""
    if not isinstance(raw_ids, str):
        return []
    return [part.strip() for part in raw_ids.split(";") if part.strip()]


def build_paper_institutions(
    papers_df: pd.DataFrame, author_map: Dict[str, Set[InstitutionEntry]]
) -> Tuple[pd.DataFrame, Counter[InstitutionCounterKey]]:
    """Attach institutions to each paper and count institution frequency."""
    institution_counter: Counter[InstitutionCounterKey] = Counter()
    institutions_col: List[str] = []

    for _, row in papers_df.iterrows():
        paper_institutions: List[str] = []

        author_ids = parse_author_ids(row.get("authorids"))
        if not author_ids:
            author_ids = []

        venue = _clean_str(row.get("venue"), "Unknown venue")

        for author_id in author_ids:
            institutions = author_map.get(author_id)
            if not institutions:
                continue

            for institution, country in institutions:
                institution_counter[(institution, country, venue)] += 1
                paper_institutions.append(institution)

        institutions_col.append("; ".join(paper_institutions))

    papers_df = papers_df.copy()
    papers_df["institutions"] = institutions_col
    return papers_df, institution_counter


def counter_to_viz_data(
    counter: Counter[InstitutionCounterKey],
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Convert the raw Counter into the structure expected by viz_data.js."""
    aggregate: Dict[Tuple[str, str], Dict[str, object]] = {}
    venues: Set[str] = set()

    for (institution, country, venue), count in counter.items():
        institution_name = _clean_str(institution, "others")
        venue_name = _clean_str(venue, "Unknown venue")
        country_name = _clean_str(country, "Others")
        venues.add(venue_name)

        entry = aggregate.setdefault(
            (institution_name, venue_name),
            {"value": 0, "countries": Counter()},
        )
        entry["value"] += int(count)
        entry["countries"][country_name] += int(count)

    records: List[Dict[str, object]] = []
    for (institution_name, venue_name), payload in aggregate.items():
        country_counts = payload["countries"].most_common()
        records.append(
            {
                "name": institution_name,
                "parent": venue_name,
                "value": int(payload["value"]),
                "venue": venue_name,
                "country_counts": [
                    {"country": country, "value": int(country_value)}
                    for country, country_value in country_counts
                ],
            }
        )

    records.sort(key=lambda item: item["value"], reverse=True)
    sorted_venues = sorted(venues, key=str.lower)
    return records, sorted_venues


def write_viz_data(data: Iterable[Dict[str, object]], venues: Iterable[str]) -> None:
    """Write the visualization payload to viz_data_unknown_country.js."""
    serialized_data = json.dumps(list(data), indent=2)
    serialized_venues = json.dumps(list(venues), indent=2)
    VIZ_DATA_PATH.write_text(
        (
            f"window.originalData = {serialized_data};\n"
            f"window.availableVenues = {serialized_venues};\n"
        ),
        encoding="utf-8",
    )


def main() -> None:
    papers_df = pd.read_csv(PAPERS_PATH)
    author_map = load_author_institutions()
    enriched_df, institution_counter = build_paper_institutions(papers_df, author_map)

    enriched_df.to_csv(OUTPUT_PAPERS_PATH, index=False)

    viz_records, venues = counter_to_viz_data(institution_counter)
    write_viz_data(viz_records, venues)


if __name__ == "__main__":
    main()
