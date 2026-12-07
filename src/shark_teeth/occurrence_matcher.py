"""Proposes ranked PBDB occurrence candidates for a tooth by fuzzy-matching its
reference and species against the Shark occurrences sheet.

Matching uses rapidfuzz, and a person always makes the final pick.

Uses rapidfuzz for author/year + species matching.
ALWAYS returns RANKED CANDIDATES, never auto-picks.

Matching strategy
-----------------
1. Parse reference "Author et al. 2004" → (author_part, year).
2. Hard-filter: year must match ref_pubyr exactly (or if year missing, skip filter).
3. Score each remaining record:
     - author_score:   token_set_ratio(author_part, ref_author)  — handles "et al." variants
     - species_score:  token_set_ratio(species, identified_name)  — handles synonyms / typos
     - locality_score: partial_ratio(locality, collection_name)   — optional
   Weights: 40% author / 40% species / 20% locality (locality weight shifts to author+species when absent)
4. Return top-N records sorted by descending score, each with a "match_score" key (0.0–1.0).

Encoding note
-------------
The CSV export has mojibake in ref_author (Latin-1 read as UTF-8).
Both sides are normalised to ASCII via NFKD + accent strip before matching,
so "Avila et al." still fuzzy-matches "Ávila et al." (garbled or not).
"""

from __future__ import annotations

import csv
import re
import unicodedata
import logging
from pathlib import Path

from rapidfuzz import fuzz

log = logging.getLogger(__name__)

# Text normalisation


def _normalise(text: str) -> str:
    """NFKD decompose -> strip combining marks -> lowercase. Makes fuzzy matching
    encoding-agnostic: 'Avila', 'Ávila', and mojibake variants all collapse."""
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
    return stripped.lower().strip()


# Reference parsing

_YEAR_RE = re.compile(r"(\d{4})\s*$")


def _parse_reference(reference: str) -> tuple[str, str]:
    """
    Split "Author(s) year" into (author_part, year).
    Returns ("", "") if reference is blank.
    """
    ref = reference.strip()
    m = _YEAR_RE.search(ref)
    if m:
        return ref[: m.start()].strip(), m.group(1)
    return ref, ""


# Matcher


class OccurrenceMatcher:
    """
    Loads the occurrences CSV once and exposes rank_candidates().

    Parameters
    ----------
    csv_path: Path to the Shark occurrences CSV (exported from Google Sheets).
    """

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.records: list[dict] = []
        self._load()

    def _load(self) -> None:
        """Load all records into memory. ~13K rows ≈ a few MB, fast to scan."""
        with self.csv_path.open(encoding="utf-8", errors="replace", newline="") as fh:
            self.records = list(csv.DictReader(fh))
        log.info(
            "Loaded %d occurrence records from %s",
            len(self.records),
            self.csv_path.name,
        )

    # Scoring

    @staticmethod
    def _score_record(
        record: dict,
        author_norm: str,
        year: str,
        species_norm: str,
        locality_norm: str,
    ) -> float:
        """Return a composite match score in [0.0, 1.0]."""
        # Hard filter on year, mismatched years are never the right occurrence
        if year and record.get("ref_pubyr", "") != year:
            return 0.0

        a = (
            fuzz.token_set_ratio(author_norm, _normalise(record.get("ref_author", "")))
            / 100.0
        )
        s = (
            fuzz.token_set_ratio(
                species_norm, _normalise(record.get("identified_name", ""))
            )
            / 100.0
        )

        if locality_norm:
            loc = (
                fuzz.partial_ratio(
                    locality_norm, _normalise(record.get("collection_name", ""))
                )
                / 100.0
            )
            return 0.40 * a + 0.40 * s + 0.20 * loc
        else:
            return 0.50 * a + 0.50 * s

    # Public interface

    def rank_candidates(
        self,
        reference: str,
        species: str,
        locality: str | None = None,
        top_n: int = 5,
        min_score: float = 0.30,
    ) -> list[dict]:
        """
        Fuzzy-match against the occurrences sheet.

        Parameters
        ----------
        reference:  "Author(s) year" string from the tooth row (e.g. "Becker et al. 2004").
        species:    Species name to match (e.g. "Squatina hassei").
        locality:   Optional locality string from the paper to improve ranking.
        top_n:      Maximum number of candidates to return.
        min_score:  Candidates with score below this threshold are dropped.

        Returns
        -------
        List of occurrence dicts, sorted by descending match_score, each with
        an added "match_score" (float) key. NEVER auto-selects, human must pick.
        """
        author_part, year = _parse_reference(reference)
        author_norm = _normalise(author_part)
        species_norm = _normalise(species)
        locality_norm = _normalise(locality or "")

        scored: list[tuple[float, dict]] = []
        for rec in self.records:
            score = self._score_record(
                rec, author_norm, year, species_norm, locality_norm
            )
            if score >= min_score:
                scored.append((score, rec))

        scored.sort(key=lambda t: t[0], reverse=True)

        results = []
        for score, rec in scored[:top_n]:
            candidate = dict(rec)
            candidate["match_score"] = round(score, 4)
            results.append(candidate)

        return results

    def lookup_queue(
        self,
        queue_path: str | Path,
        top_n: int = 5,
        skip_excluded: bool = True,
    ) -> list[dict]:
        """
        For every row in the review queue that lacks a PBDB_occurrence, look up
        candidates and return a list of result dicts:
          {tooth_id, reference, species, candidates: [...]}

        Designed for the CLI, results go to stdout for human inspection.
        """
        import csv as _csv

        queue_path = Path(queue_path)
        if not queue_path.exists():
            log.warning("Review queue not found: %s", queue_path)
            return []

        with queue_path.open(encoding="utf-8", newline="") as fh:
            rows = list(_csv.DictReader(fh))

        results = []
        for row in rows:
            if skip_excluded and row.get("meta_excluded") == "True":
                continue
            if row.get("PBDB_occurrence"):
                continue  # already filled in

            ref = row.get("Reference", "")
            species = row.get("Species", "")
            if not ref or not species:
                continue

            candidates = self.rank_candidates(ref, species, top_n=top_n)
            results.append(
                {
                    "tooth_id": row["Tooth_ID"],
                    "reference": ref,
                    "species": species,
                    "candidates": candidates,
                }
            )

        return results


# CLI entry point

if __name__ == "__main__":
    import argparse
    import json
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Look up PBDB occurrence candidates for a tooth row or the whole review queue."
    )
    parser.add_argument(
        "--occurrences",
        default=os.getenv("OCCURRENCES_CSV_PATH", "-Shark occurrences - Sheet1.csv"),
        help="Path to the Shark occurrences CSV",
    )
    parser.add_argument(
        "--queue", default=os.getenv("REVIEW_QUEUE_PATH", "review_queue.csv")
    )
    parser.add_argument("--top", type=int, default=5, help="Max candidates per row")
    # Single-lookup mode (bypass queue)
    parser.add_argument("--reference", help='e.g. "Becker et al. 2004"')
    parser.add_argument("--species", help='e.g. "Squatina hassei"')
    parser.add_argument("--locality", help="Optional locality string")
    args = parser.parse_args()

    matcher = OccurrenceMatcher(args.occurrences)

    if args.reference and args.species:
        candidates = matcher.rank_candidates(
            args.reference, args.species, locality=args.locality, top_n=args.top
        )
        print(json.dumps(candidates, indent=2, ensure_ascii=False))
    else:
        results = matcher.lookup_queue(args.queue, top_n=args.top)
        for entry in results:
            print(
                f"\n=== Tooth_ID {entry['tooth_id']}  {entry['species']}  [{entry['reference']}] ==="
            )
            if not entry["candidates"]:
                print("  (no candidates above threshold)")
            for i, c in enumerate(entry["candidates"], 1):
                print(
                    f"  {i}. score={c['match_score']:.2f}  occ={c['occurrence_no']:>10s}"
                    f"  {c['identified_name']:<35s}  {c['ref_author']} {c['ref_pubyr']}"
                    f"  [{c['collection_name']}]"
                )
