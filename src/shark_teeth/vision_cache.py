"""Caches Gemini vision results by image hash and records per-paper progress so an
interrupted ingest can resume.

Keyed by (content_hash, call_type). content_hash is a SHA-256 digest of the
image bytes (or any compound of bytes) so identical images across papers hit
the same cache entry and never spend quota twice.

Also tracks per-paper ingest progress (which captions have been fully processed)
so a mid-paper crash can resume from the last completed caption.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, UTC
from pathlib import Path


# Hash helpers


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compound_hash(*parts: bytes) -> str:
    """SHA-256 over the concatenation of all byte strings."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


# Cache class


class VisionCache:
    """
    Thin SQLite wrapper.

    Two tables:
      vision_cache    — stores Gemini call results
      ingest_progress, tracks which captions have been committed to the queue
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS vision_cache (
                    content_hash TEXT NOT NULL,
                    call_type    TEXT NOT NULL,
                    result_json  TEXT NOT NULL,
                    created_at   TEXT NOT NULL,
                    PRIMARY KEY (content_hash, call_type)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ingest_progress (
                    pdf_path      TEXT NOT NULL,
                    caption_index INTEGER NOT NULL,
                    tooth_ids_json TEXT NOT NULL,
                    PRIMARY KEY (pdf_path, caption_index)
                )
            """)

    # Vision result cache

    def get(self, content_hash: str, call_type: str) -> dict | list | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT result_json FROM vision_cache "
                "WHERE content_hash=? AND call_type=?",
                (content_hash, call_type),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, content_hash: str, call_type: str, result: dict | list) -> None:
        now = datetime.now(UTC).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO vision_cache "
                "(content_hash, call_type, result_json, created_at) VALUES (?, ?, ?, ?)",
                (content_hash, call_type, json.dumps(result), now),
            )

    # Ingest progress

    def is_caption_done(self, pdf_path: str, caption_index: int) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM ingest_progress WHERE pdf_path=? AND caption_index=?",
                (pdf_path, caption_index),
            ).fetchone()
        return row is not None

    def mark_caption_done(
        self,
        pdf_path: str,
        caption_index: int,
        tooth_ids: list[int],
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO ingest_progress "
                "(pdf_path, caption_index, tooth_ids_json) VALUES (?, ?, ?)",
                (pdf_path, caption_index, json.dumps(tooth_ids)),
            )

    def get_progress(self, pdf_path: str) -> dict[int, list[int]]:
        """Return {caption_index: [tooth_ids]} for all completed captions of a paper."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT caption_index, tooth_ids_json FROM ingest_progress WHERE pdf_path=?",
                (pdf_path,),
            ).fetchall()
        return {r[0]: json.loads(r[1]) for r in rows}
