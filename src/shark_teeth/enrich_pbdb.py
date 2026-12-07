"""Fills missing PBDB occurrence numbers in queue.db with the best match from the Shark
occurrences sheet when its score reaches MIN_SCORE.

Usage:
  python -m shark_teeth.enrich_pbdb [options]

  --db PATH           Path to queue.db (default: queue.db)
  --occurrences PATH  Path to Shark occurrences CSV
                      (default: -Shark occurrences - Sheet1.csv)
  --min-score FLOAT   Minimum match_score to accept (default: 0.7)
  --dry-run           Print matches without writing to DB
  --source-pdf PAT    Only enrich rows from PDFs matching this substring
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path

log = logging.getLogger(__name__)

_DEFAULT_DB = "queue.db"
_DEFAULT_CSV = "-Shark occurrences - Sheet1.csv"
_MIN_SCORE = 0.7


def enrich_pbdb_occurrences(
    db_path: str | Path = _DEFAULT_DB,
    occurrences_csv: str | Path = _DEFAULT_CSV,
    min_score: float = _MIN_SCORE,
    dry_run: bool = False,
    source_pdf_filter: str | None = None,
) -> dict:
    """
    Populate PBDB_occurrence for queue.db rows that have NULL occurrence.

    Returns a summary dict:
        {
          "examined": int,     # unique (Reference, Species) pairs examined
          "matched": int,      # pairs where score >= min_score
          "rows_updated": int, # DB rows actually written
          "details": [...]     # one entry per matched pair
        }
    """
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from shark_teeth.occurrence_matcher import OccurrenceMatcher

    matcher = OccurrenceMatcher(occurrences_csv)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    sql = """
        SELECT DISTINCT Reference, Species
        FROM teeth
        WHERE meta_excluded = 0
          AND (meta_is_modern IS NULL OR meta_is_modern = '0' OR meta_is_modern = 0)
          AND (PBDB_occurrence IS NULL OR PBDB_occurrence = '')
          AND Reference IS NOT NULL AND Reference != ''
          AND Species   IS NOT NULL AND Species   != ''
    """
    if source_pdf_filter:
        sql += f" AND meta_source_pdf LIKE '%{source_pdf_filter}%'"

    cur.execute(sql)
    pairs = [(r["Reference"], r["Species"]) for r in cur.fetchall()]

    summary: dict = {
        "examined": len(pairs),
        "matched": 0,
        "rows_updated": 0,
        "details": [],
    }

    for ref, species in pairs:
        candidates = matcher.rank_candidates(ref, species, top_n=3)
        if not candidates:
            continue
        top = candidates[0]
        score = top.get("match_score", 0.0)
        if score < min_score:
            continue

        # Genus guard: reject if the genus (first token) of the matched name
        # doesn't fuzzy-match the genus of the DB species name.  This catches
        # false positives where the author/year score pulls up a correct paper
        # but the wrong species (e.g. "Serratolamna khderii" -> "Protolamna borodini").
        from rapidfuzz import fuzz as _fuzz

        db_genus = species.split()[0].lower() if species.strip() else ""
        matched_name = top.get("identified_name", "")
        matched_genus = matched_name.split()[0].lower() if matched_name.strip() else ""
        if db_genus and matched_genus:
            genus_sim = _fuzz.ratio(db_genus, matched_genus)
            if genus_sim < 75:
                log.debug(
                    "Genus mismatch — skip: %s vs %s (score=%.3f genus_sim=%d)",
                    db_genus,
                    matched_genus,
                    score,
                    genus_sim,
                )
                continue

        occ_no = str(top.get("occurrence_no", ""))
        if not occ_no:
            continue

        detail = {
            "Reference": ref,
            "Species": species,
            "score": round(score, 4),
            "occurrence_no": occ_no,
            "matched_name": top.get("identified_name", ""),
            "matched_author": top.get("ref_author", ""),
            "matched_pubyr": top.get("ref_pubyr", ""),
        }
        summary["matched"] += 1
        summary["details"].append(detail)

        if not dry_run:
            update_cur = conn.cursor()
            update_cur.execute(
                """UPDATE teeth
                   SET PBDB_occurrence = ?
                   WHERE meta_excluded = 0
                     AND Reference = ? AND Species = ?
                     AND (PBDB_occurrence IS NULL OR PBDB_occurrence = '')""",
                (occ_no, ref, species),
            )
            n = update_cur.rowcount
            summary["rows_updated"] += n
            detail["rows_updated"] = n

    if not dry_run:
        conn.commit()
    conn.close()
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    p = argparse.ArgumentParser(
        description="Enrich queue.db rows with PBDB occurrences"
    )
    p.add_argument("--db", default=_DEFAULT_DB)
    p.add_argument("--occurrences", default=_DEFAULT_CSV)
    p.add_argument("--min-score", type=float, default=_MIN_SCORE)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--source-pdf", default=None, metavar="PAT")
    args = p.parse_args()

    result = enrich_pbdb_occurrences(
        db_path=args.db,
        occurrences_csv=args.occurrences,
        min_score=args.min_score,
        dry_run=args.dry_run,
        source_pdf_filter=args.source_pdf,
    )

    print(f"\nExamined {result['examined']} unique (Reference, Species) pairs")
    print(f"Matched  {result['matched']} above score {args.min_score}")
    if not args.dry_run:
        print(f"Updated  {result['rows_updated']} DB rows")
    else:
        print("(dry-run — no DB writes)")

    print()
    for d in result["details"]:
        print(
            f"  score={d['score']:.3f}  occ={d['occurrence_no']:>10s}"
            f"  {d['Species']:<40s}  [{d['Reference']}]"
            f"  → {d['matched_name']} ({d['matched_author']} {d['matched_pubyr']})"
        )
        if not args.dry_run:
            print(f"           rows updated: {d.get('rows_updated', 0)}")
