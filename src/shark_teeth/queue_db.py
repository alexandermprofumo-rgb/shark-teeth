"""SQLite review queue that the ingestion worker writes and the review app edits, with a
CSV copy kept in sync.

Design
------
- WAL mode so the review app can read while the worker inserts.
- All public methods create and close their own connection, safe to call
  from any thread or process.
- CSV is kept in sync after every mutation (human-readable sidecar).
- Auto-migrates from an existing CSV on first instantiation when the
  teeth table is empty.

Ownership rules (enforced at the layer)
----------------------------------------
WORKER    → insert_drafts(), upsert_paper(), mark_paper_ready()
            Never touches rows where meta_approved/excluded/committed = True.
REVIEW APP → update_tooth() / update_rows()
             Forbidden from writing paper_hash or draft_at.
"""

from __future__ import annotations

import contextlib
import csv
import logging
import sqlite3
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from shark_teeth.review_queue import _ID_START
from shark_teeth.schema import ReviewRow

log = logging.getLogger(__name__)

# Columns the worker owns, review app must never touch these
_WORKER_COLS = frozenset({"paper_hash", "draft_at", "Tooth_ID"})

# Boolean-ish values considered "truthy" in stored strings
_TRUTHY = frozenset({"true", "1", "yes"})


def _truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in _TRUTHY


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class QueueDB:
    """
    SQLite-backed replacement for ReviewQueue.

    Parameters
    ----------
    db_path:   Path to the SQLite database file (created if absent).
    csv_path:  Path to the CSV sidecar (created/overwritten on every write).
               Defaults to db_path with .csv extension.
    """

    def __init__(
        self,
        db_path: str | Path = "queue.db",
        csv_path: str | Path | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_path = (
            Path(csv_path) if csv_path else self._db_path.with_suffix(".csv")
        )
        # Expose .path like ReviewQueue so existing callers don't break
        self.path = self._csv_path
        self._init_db()
        self._maybe_migrate()

    # Connection context manager

    @contextlib.contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self._db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        tooth_cols = ", ".join(
            f'"{c}" TEXT' for c in ReviewRow.csv_fieldnames() if c != "Tooth_ID"
        )
        with self._conn() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS teeth (
                    Tooth_ID  INTEGER PRIMARY KEY,
                    paper_hash TEXT,
                    draft_at  TEXT DEFAULT (datetime('now','utc')),
                    {tooth_cols}
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS papers (
                    paper_hash   TEXT PRIMARY KEY,
                    filename     TEXT NOT NULL,
                    pdf_path     TEXT NOT NULL,
                    status       TEXT NOT NULL DEFAULT 'discovered',
                    n_teeth      INTEGER DEFAULT 0,
                    n_done       INTEGER DEFAULT 0,
                    error        TEXT,
                    discovered_at TEXT DEFAULT (datetime('now','utc')),
                    ready_at     TEXT
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_teeth_paper ON teeth(paper_hash)"
            )
            # Monotonic Tooth_ID high-water mark. next_id() never returns a value
            # at or below this, even after rows are deleted, so a re-ingest can
            # never reuse an ID that a prior run already handed out, the failure
            # mode that let re-ingested papers silently clobber earlier rows.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS seq (key TEXT PRIMARY KEY, value INTEGER)"
            )
            # Self-healing column migration: add any ReviewRow field that a pre-existing
            # teeth table is missing (e.g. meta_caption_index). Keeps old DBs readable
            # by new code without a manual migration.
            existing = {r[1] for r in conn.execute("PRAGMA table_info(teeth)")}
            for c in ReviewRow.csv_fieldnames():
                if c != "Tooth_ID" and c not in existing:
                    conn.execute(f'ALTER TABLE teeth ADD COLUMN "{c}" TEXT')

    # Auto-migration from CSV

    def _maybe_migrate(self) -> None:
        """If teeth table is empty AND a CSV exists, import it."""
        if not self._csv_path.exists():
            return
        with self._conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM teeth").fetchone()[0]
            if count > 0:
                return  # already populated

        log.info("Migrating %s → %s", self._csv_path.name, self._db_path.name)
        try:
            rows = list(
                csv.DictReader(self._csv_path.open(newline="", encoding="utf-8"))
            )
        except Exception as exc:
            log.warning("Migration skipped — could not read CSV: %s", exc)
            return

        if not rows:
            return

        # Group by source PDF to create paper records
        by_pdf: dict[str, list[dict]] = {}
        for r in rows:
            key = r.get("meta_source_pdf") or "unknown"
            by_pdf.setdefault(key, []).append(r)

        with self._conn() as conn:
            for pdf, pdf_rows in by_pdf.items():
                h = _file_hash_or_path_hash(pdf)
                conn.execute(
                    """INSERT OR IGNORE INTO papers
                       (paper_hash, filename, pdf_path, status, n_teeth, n_done, ready_at)
                       VALUES (?, ?, ?, 'ready', ?, ?, ?)""",
                    (h, Path(pdf).name, pdf, len(pdf_rows), len(pdf_rows), _now_iso()),
                )
            for r in rows:
                pdf = r.get("meta_source_pdf") or "unknown"
                h = _file_hash_or_path_hash(pdf)
                tid = r.get("Tooth_ID")
                if not tid:
                    continue
                other = {k: v for k, v in r.items() if k != "Tooth_ID"}
                cols = ["Tooth_ID", "paper_hash"] + list(other.keys())
                placeholders = ", ".join("?" * len(cols))
                vals = [int(tid), h] + list(other.values())
                conn.execute(
                    f"INSERT OR IGNORE INTO teeth ({', '.join(f'[{c}]' for c in cols)})"
                    f" VALUES ({placeholders})",
                    vals,
                )

        log.info("Migration complete: %d rows imported", len(rows))
        # CSV already exists, no need to re-sync

    # ReviewQueue-compatible interface

    def next_id(self) -> int:
        """Return next available Tooth_ID.

        Max of (current table MAX, persisted high-water, _ID_START) + 1.  The
        high-water floor means a re-ingest after rows were deleted still hands
        out fresh IDs above everything ever used, instead of reusing IDs that
        old external references (or a crashed run) may still point at.
        """
        with self._conn() as conn:
            cur_max = conn.execute("SELECT MAX(Tooth_ID) FROM teeth").fetchone()[0]
            hw = conn.execute("SELECT value FROM seq WHERE key='tooth_hw'").fetchone()
            hw_val = hw[0] if hw else None
            floor = max(
                cur_max if cur_max is not None else _ID_START,
                hw_val if hw_val is not None else _ID_START,
                _ID_START,
            )
            return floor + 1

    def present_caption_indices(self, source_pdf: str) -> set[int]:
        """Caption indices for `source_pdf` that already have at least one row in
        the queue.  This is the authoritative 'is this caption done?' signal,
        derived from the queue itself, so a queue rebuild can never leave a
        caption marked done with no rows behind it (the silent data-loss path).
        """
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT meta_caption_index FROM teeth "
                "WHERE meta_source_pdf = ? AND meta_caption_index IS NOT NULL "
                "AND meta_caption_index != ''",
                (source_pdf,),
            ).fetchall()
        out: set[int] = set()
        for r in rows:
            try:
                out.add(int(r[0]))
            except (TypeError, ValueError):
                continue
        return out

    def read_all(self) -> list[dict]:
        """All rows as plain dicts ordered by Tooth_ID.

        All values are returned as strings (matching CSV behaviour) so existing
        callers that compare r["Tooth_ID"] == "1" continue to work.
        """
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM teeth ORDER BY Tooth_ID").fetchall()
            return [
                {k: ("" if v is None else str(v)) for k, v in dict(r).items()}
                for r in rows
            ]

    def read_pending(self) -> list[dict]:
        """Rows that are not excluded."""
        return [
            r for r in self.read_all() if not _truthy(r.get("meta_excluded", False))
        ]

    def append(self, row: ReviewRow, paper_hash: str | None = None) -> None:
        self._insert_tooth(row.to_csv_dict(), paper_hash)
        self._sync_csv()

    def append_many(
        self,
        rows: list[ReviewRow],
        paper_hash: str | None = None,
    ) -> None:
        with self._conn() as conn:
            for row in rows:
                self._insert_tooth_conn(conn, row.to_csv_dict(), paper_hash)
        self._sync_csv()
        for row in rows:
            label = (
                f"[EXCLUDED: {row.meta_exclusion_reason}]" if row.meta_excluded else ""
            )
            log.info(
                "Queued Tooth_ID=%d  %s  %s",
                row.Tooth_ID,
                row.Species or "?",
                label,
            )

    def update_rows(self, updates: dict[str, dict]) -> None:
        """
        Patch fields on existing rows keyed by Tooth_ID string.
        Review-app–owned operation: writing _WORKER_COLS raises ValueError.
        """
        if not updates:
            return
        with self._conn() as conn:
            # Field names become column names in the UPDATE, and the review app
            # passes them through from its request body. Only real columns are
            # accepted, so a name can neither break out of its quotes nor reach
            # a column it should not; everything is checked before anything is
            # written.
            columns = {r[1] for r in conn.execute("PRAGMA table_info(teeth)")}
            for fields in updates.values():
                bad = _WORKER_COLS & set(fields)
                if bad:
                    raise ValueError(
                        f"Review app must not write worker-owned columns: {bad}"
                    )
                unknown = set(fields) - columns
                if unknown:
                    raise ValueError(f"Unknown column(s): {sorted(unknown)}")
            for tid_str, fields in updates.items():
                if not fields:
                    continue
                sets = ", ".join(f'"{k}" = ?' for k in fields)
                conn.execute(
                    f"UPDATE teeth SET {sets} WHERE Tooth_ID = ?",
                    [*fields.values(), int(tid_str)],
                )
        self._sync_csv()

    # Worker-only paper management

    def upsert_paper(self, paper_hash: str, **fields: Any) -> None:
        """Insert or update a row in the papers table."""
        with self._conn() as conn:
            exists = conn.execute(
                "SELECT 1 FROM papers WHERE paper_hash = ?", (paper_hash,)
            ).fetchone()
            if exists:
                if not fields:
                    return
                sets = ", ".join(f"{k} = ?" for k in fields)
                conn.execute(
                    f"UPDATE papers SET {sets} WHERE paper_hash = ?",
                    [*fields.values(), paper_hash],
                )
            else:
                cols = ["paper_hash"] + list(fields.keys())
                ph = ", ".join("?" * len(cols))
                conn.execute(
                    f"INSERT INTO papers ({', '.join(cols)}) VALUES ({ph})",
                    [paper_hash, *fields.values()],
                )

    def get_paper(self, paper_hash: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE paper_hash = ?", (paper_hash,)
            ).fetchone()
            return dict(row) if row else None

    def list_papers(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY discovered_at"
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_paper_ready(self, paper_hash: str, n_teeth: int) -> None:
        self.upsert_paper(
            paper_hash,
            status="ready",
            n_teeth=n_teeth,
            n_done=n_teeth,
            ready_at=_now_iso(),
        )

    def increment_paper_done(self, paper_hash: str, delta: int = 1) -> None:
        """Increment n_done for live progress tracking."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE papers SET n_done = n_done + ? WHERE paper_hash = ?",
                (delta, paper_hash),
            )

    def _insert_tooth(self, flat: dict, paper_hash: str | None) -> None:
        with self._conn() as conn:
            self._insert_tooth_conn(conn, flat, paper_hash)

    @staticmethod
    def _insert_tooth_conn(
        conn: sqlite3.Connection,
        flat: dict,
        paper_hash: str | None,
    ) -> None:
        tid = flat.get("Tooth_ID")
        if tid is None:
            raise ValueError("ReviewRow missing Tooth_ID")
        other = {k: v for k, v in flat.items() if k != "Tooth_ID"}
        extra = {"paper_hash": paper_hash} if paper_hash is not None else {}
        all_fields = {**other, **extra}
        cols = ["Tooth_ID"] + list(all_fields.keys())
        ph = ", ".join("?" * len(cols))
        cur = conn.execute(
            f"INSERT OR IGNORE INTO teeth ({', '.join(f'[{c}]' for c in cols)})"
            f" VALUES ({ph})",
            [int(tid), *all_fields.values()],
        )
        if cur.rowcount == 0:
            # INSERT OR IGNORE silently dropped this row because Tooth_ID already
            # exists. With the high-water next_id() this should never happen; if it
            # does, surface it loudly rather than losing the row without a trace.
            log.warning(
                "Tooth_ID %s already present — INSERT IGNORED (possible ID reuse / "
                "duplicate append). Row NOT written.",
                tid,
            )
        else:
            # Advance the persisted high-water mark so this ID is never reused.
            conn.execute(
                "INSERT INTO seq (key, value) VALUES ('tooth_hw', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = MAX(value, excluded.value)",
                (int(tid),),
            )

    def _sync_csv(self) -> None:
        """Rewrite the CSV sidecar from current DB state."""
        rows = self.read_all()
        fieldnames = ReviewRow.csv_fieldnames()
        with self._csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def _file_hash_or_path_hash(path_str: str) -> str:
    """SHA-256 of file content if file exists, else SHA-256 of path string."""
    import hashlib

    p = Path(path_str)
    if p.exists():
        return hashlib.sha256(p.read_bytes()).hexdigest()
    return hashlib.sha256(path_str.encode()).hexdigest()
