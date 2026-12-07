"""CSV review queue where draft tooth rows wait for approval, apart from the master
spreadsheets.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from shark_teeth.schema import ReviewRow

log = logging.getLogger(__name__)

_ID_START = 1999  # IDs start at 2000; lower range reserved for manually added teeth


class ReviewQueue:
    def __init__(self, path: str | Path = "review_queue.csv") -> None:
        self.path = Path(path)

    # ID management

    def next_id(self) -> int:
        """Return the next available Tooth_ID (max existing + 1)."""
        rows = self.read_all()
        if not rows:
            return _ID_START + 1
        ids = []
        for r in rows:
            try:
                ids.append(int(r["Tooth_ID"]))
            except (KeyError, ValueError):
                pass
        return max(ids, default=_ID_START) + 1

    def read_all(self) -> list[dict]:
        """Return all rows as plain dicts (CSV as-is, no Pydantic parsing)."""
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def read_pending(self) -> list[dict]:
        """Return rows that are not excluded."""
        return [r for r in self.read_all() if r.get("meta_excluded", "False") != "True"]

    def append(self, row: ReviewRow) -> None:
        """Append one draft row. Creates the file and header if needed."""
        flat = row.to_csv_dict()
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ReviewRow.csv_fieldnames())
            if write_header:
                writer.writeheader()
            writer.writerow(flat)
        label = f"[EXCLUDED: {row.meta_exclusion_reason}]" if row.meta_excluded else ""
        log.info("Queued Tooth_ID=%d  %s  %s", row.Tooth_ID, row.Species or "?", label)

    def append_many(self, rows: list[ReviewRow], paper_hash=None) -> None:
        for row in rows:
            self.append(row)

    def update_rows(self, updates: dict[str, dict]) -> None:
        """
        Patch fields of existing rows keyed by Tooth_ID (str).

        Reads the CSV, applies updates, rewrites in place.  This is the ONLY
        write path that modifies existing rows (e.g., marking a row committed).
        New unknown keys in ``updates`` are silently merged into the row dict;
        they will appear as extra columns on rewrite.
        """
        if not updates:
            return
        all_rows = self.read_all()
        for row in all_rows:
            tid = row.get("Tooth_ID", "")
            if tid in updates:
                row.update(updates[tid])
        fieldnames = ReviewRow.csv_fieldnames()
        with self.path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        log.debug("update_rows: patched %d row(s)", len(updates))
