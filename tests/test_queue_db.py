"""Tests QueueDB, the SQLite queue with its CSV copy.

Covers:
- next_id starts at _ID_START + 1 when empty
- append / append_many inserts rows and syncs CSV
- read_all returns all-string dicts ordered by Tooth_ID
- update_rows patches fields and syncs CSV
- update_rows raises on worker-owned columns
- paper management: upsert_paper, get_paper, list_papers, mark_paper_ready
- auto-migration from CSV on first instantiation
- idempotent insert (INSERT OR IGNORE)
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from shark_teeth.queue_db import QueueDB
from shark_teeth.review_queue import _ID_START
from shark_teeth.schema import ReviewRow


def _row(
    tooth_id: int, species: str = "Carcharias taurus", pdf: str = "p.pdf"
) -> ReviewRow:
    return ReviewRow(
        Tooth_ID=tooth_id,
        Species=species,
        Reference="Auth 2020",
        Figure="1A",
        meta_source_pdf=pdf,
    )


@pytest.fixture()
def db(tmp_path):
    return QueueDB(tmp_path / "queue.db", csv_path=tmp_path / "queue.csv")


# next_id


def test_next_id_empty(db):
    assert db.next_id() == _ID_START + 1


def test_next_id_after_insert(db):
    db.append(_row(2000))
    assert db.next_id() == 2001


def test_append_stores_row(db):
    db.append(_row(2000))
    rows = db.read_all()
    assert len(rows) == 1
    assert rows[0]["Tooth_ID"] == "2000"
    assert rows[0]["Species"] == "Carcharias taurus"


def test_append_many_stores_all(db):
    db.append_many([_row(2000), _row(2001)])
    assert len(db.read_all()) == 2


def test_read_all_returns_strings(db):
    db.append(_row(2000))
    row = db.read_all()[0]
    # All values must be strings (CSV-compatible)
    for v in row.values():
        assert isinstance(v, str), f"Expected str, got {type(v)} for value {v!r}"


def test_read_all_ordered(db):
    db.append_many([_row(2002), _row(2000), _row(2001)])
    ids = [r["Tooth_ID"] for r in db.read_all()]
    assert ids == ["2000", "2001", "2002"]


def test_idempotent_insert(db):
    """Inserting same Tooth_ID twice must not duplicate."""
    db.append(_row(2000))
    db.append(_row(2000))
    assert len(db.read_all()) == 1


# CSV sidecar


def test_csv_synced_after_append(db):
    db.append(_row(2000))
    csv_rows = list(csv.DictReader(db._csv_path.open()))
    assert len(csv_rows) == 1
    assert csv_rows[0]["Tooth_ID"] == "2000"


def test_csv_synced_after_update(db):
    db.append(_row(2000))
    db.update_rows({"2000": {"Species": "New species"}})
    csv_rows = list(csv.DictReader(db._csv_path.open()))
    assert csv_rows[0]["Species"] == "New species"


# update_rows


def test_update_rows_patches_field(db):
    db.append(_row(2000))
    db.update_rows({"2000": {"meta_approved": "True"}})
    row = db.read_all()[0]
    assert row["meta_approved"] == "True"


def test_update_rows_rejects_worker_cols(db):
    db.append(_row(2000))
    with pytest.raises(ValueError, match="worker-owned"):
        db.update_rows({"2000": {"paper_hash": "abc"}})


def test_update_rows_noop_on_empty(db):
    db.append(_row(2000))
    db.update_rows({})  # should not raise


# Paper management


def test_upsert_paper_insert(db):
    db.upsert_paper("hash1", filename="p.pdf", pdf_path="/p.pdf", status="ingesting")
    p = db.get_paper("hash1")
    assert p is not None
    assert p["status"] == "ingesting"


def test_upsert_paper_update(db):
    db.upsert_paper("hash1", filename="p.pdf", pdf_path="/p.pdf", status="ingesting")
    db.upsert_paper("hash1", status="ready", n_teeth=5, n_done=5)
    p = db.get_paper("hash1")
    assert p["status"] == "ready"
    assert p["n_teeth"] == 5


def test_get_paper_missing(db):
    assert db.get_paper("nonexistent") is None


def test_mark_paper_ready(db):
    db.upsert_paper("h", filename="p.pdf", pdf_path="/p.pdf", status="ingesting")
    db.mark_paper_ready("h", n_teeth=3)
    p = db.get_paper("h")
    assert p["status"] == "ready"
    assert p["n_teeth"] == 3
    assert p["ready_at"] is not None


def test_list_papers_ordered(db):
    db.upsert_paper("h1", filename="a.pdf", pdf_path="/a.pdf", status="ready")
    db.upsert_paper("h2", filename="b.pdf", pdf_path="/b.pdf", status="ingesting")
    papers = db.list_papers()
    assert len(papers) == 2


# paper_hash threading


def test_paper_hash_stored_on_teeth(db):
    db.upsert_paper("h1", filename="p.pdf", pdf_path="/p.pdf", status="ingesting")
    db.append_many([_row(2000), _row(2001)], paper_hash="h1")
    with db._conn() as conn:
        hashes = [
            r[0]
            for r in conn.execute(
                "SELECT paper_hash FROM teeth ORDER BY Tooth_ID"
            ).fetchall()
        ]
    assert hashes == ["h1", "h1"]


# Auto-migration from CSV


def test_migrates_from_existing_csv(tmp_path):
    csv_path = tmp_path / "old.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ReviewRow.csv_fieldnames())
        w.writeheader()
        w.writerow(
            ReviewRow(
                Tooth_ID=2000,
                Species="C. taurus",
                Reference="A 2020",
                Figure="1A",
                meta_source_pdf="old.pdf",
            ).to_csv_dict()
        )

    db = QueueDB(tmp_path / "queue.db", csv_path=csv_path)
    rows = db.read_all()
    assert len(rows) == 1
    assert rows[0]["Tooth_ID"] == "2000"


def test_migration_skipped_if_db_populated(tmp_path):
    csv_path = tmp_path / "old.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ReviewRow.csv_fieldnames())
        w.writeheader()
        w.writerow(
            ReviewRow(
                Tooth_ID=2000,
                Species="C. taurus",
                Reference="A 2020",
                Figure="1A",
                meta_source_pdf="old.pdf",
            ).to_csv_dict()
        )

    # First instantiation migrates
    db = QueueDB(tmp_path / "queue.db", csv_path=csv_path)
    db.append(_row(2001))
    # Second instantiation should NOT re-migrate (no duplicates)
    db2 = QueueDB(tmp_path / "queue.db", csv_path=csv_path)
    assert len(db2.read_all()) == 2


# Data-loss mechanism fix (Stage A, step 1)


def _cap_row(tooth_id, cap_idx, pdf="p.pdf"):
    return ReviewRow(
        Tooth_ID=tooth_id,
        Species="Carcharias taurus",
        meta_source_pdf=pdf,
        meta_caption_index=cap_idx,
    )


def test_present_caption_indices_derived_from_queue():
    with tempfile.TemporaryDirectory() as d:
        db = QueueDB(Path(d) / "q.db", Path(d) / "q.csv")
        db.append_many([_cap_row(2001, 0), _cap_row(2002, 0), _cap_row(2003, 2)])
        assert db.present_caption_indices("p.pdf") == {0, 2}
        assert db.present_caption_indices("other.pdf") == set()


def test_next_id_never_reuses_after_delete():
    """The high-water mark must keep next_id above any ID ever used, even after
    the row is deleted, this is what stops re-ingest from clobbering."""
    with tempfile.TemporaryDirectory() as d:
        dbp = Path(d) / "q.db"
        db = QueueDB(dbp, Path(d) / "q.csv")
        db.append_many([_cap_row(2001, 0), _cap_row(2002, 0)])
        assert db.next_id() == 2003
        # Simulate a rebuild/reset that deletes the rows
        with db._conn() as conn:
            conn.execute("DELETE FROM teeth")
        assert db.read_all() == []
        # MAX+1 would now hand back 2001 and reuse it; high-water must prevent that
        assert db.next_id() == 2003


def test_caption_progress_regenerates_after_row_loss():
    """After a caption's rows are lost, the queue no longer reports it done, so
    a re-ingest would regenerate it (the fix for the silent data-loss path)."""
    with tempfile.TemporaryDirectory() as d:
        db = QueueDB(Path(d) / "q.db", Path(d) / "q.csv")
        db.append_many([_cap_row(2001, 0), _cap_row(2002, 1)])
        assert db.present_caption_indices("p.pdf") == {0, 1}
        with db._conn() as conn:
            conn.execute("DELETE FROM teeth WHERE meta_caption_index = '1'")
        # caption 1 is no longer 'done' -> re-ingest will reprocess it
        assert db.present_caption_indices("p.pdf") == {0}
