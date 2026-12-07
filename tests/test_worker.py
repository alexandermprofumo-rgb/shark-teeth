"""Tests IngestionWorker on new papers, repeated drops, edits during review and quota
interruptions.

Scenarios
1. New paper drop → ingests → appears as ready + SSE event would fire
2. Re-dropping same hash → no-op (no dupes)
3. Worker INSERT during active review → in-review row untouched
4. Quota hit mid-batch → worker checkpoints, paper stays 'ingesting'
5. Half-ingested paper never surfaced as 'ready'
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch


from shark_teeth.queue_db import QueueDB
from shark_teeth.schema import ReviewRow
from shark_teeth.worker import IngestionWorker, sha256_file


def _make_pdf(path: Path, content: bytes = b"%PDF-1.4 fake") -> Path:
    path.write_bytes(content)
    return path


def _make_worker(tmp_path: Path, db: QueueDB, dry_run: bool = True):
    from shark_teeth.gemini_client import GeminiClient

    client = GeminiClient(dry_run=dry_run)
    return IngestionWorker(
        watch_dir=tmp_path / "papers",
        db=db,
        client=client,
        output_dir=tmp_path / "review_data",
        poll_interval=0,
    )


def _stub_ingest_paper(rows=None, errors=None):
    """Return a mock for ingest_paper that yields given rows."""
    from shark_teeth.pdf_ingestion import IngestResult

    rows = rows or []
    errors = errors or []
    mock = MagicMock(return_value=IngestResult(rows=rows, errors=errors))
    return mock


def _tooth_row(tid: int, excluded: bool = False) -> ReviewRow:
    return ReviewRow(
        Tooth_ID=tid,
        Species="Carcharias taurus",
        Reference="Auth 2020",
        Figure="1A",
        meta_source_pdf="p.pdf",
        meta_excluded=excluded,
    )


# sha256_file


def test_sha256_file(tmp_path):
    p = _make_pdf(tmp_path / "p.pdf", b"hello")
    h = sha256_file(p)
    assert h == hashlib.sha256(b"hello").hexdigest()


# Test 1: new paper -> ready


def test_new_paper_becomes_ready(tmp_path):
    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")
    worker = _make_worker(tmp_path, db)
    worker.watch_dir.mkdir(parents=True, exist_ok=True)

    pdf = _make_pdf(worker.watch_dir / "paper.pdf")
    rows = [_tooth_row(2000), _tooth_row(2001)]

    with patch("shark_teeth.worker.ingest_paper", _stub_ingest_paper(rows=rows)):
        worker.run_once()

    paper_hash = sha256_file(pdf)
    paper = db.get_paper(paper_hash)
    assert paper is not None
    assert paper["status"] == "ready"
    assert paper["n_teeth"] == 2  # non-excluded count


# Test 2: re-drop same hash -> no-op


def test_redrop_same_hash_noop(tmp_path):
    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")
    worker = _make_worker(tmp_path, db)
    worker.watch_dir.mkdir(parents=True, exist_ok=True)

    _make_pdf(worker.watch_dir / "paper.pdf")
    mock_ingest = _stub_ingest_paper(rows=[_tooth_row(2000)])

    with patch("shark_teeth.worker.ingest_paper", mock_ingest):
        worker.run_once()  # first run, ingests and marks ready
        worker.run_once()  # second run, paper is 'ready', must skip

    # ingest_paper must be called exactly once (second scan sees status=ready)
    assert mock_ingest.call_count == 1


# Test 3: worker INSERT during active review -> row untouched


def test_worker_insert_does_not_touch_reviewed_row(tmp_path):
    """
    Worker inserting new teeth must never modify rows already under review.
    Tested directly at the QueueDB layer (no need to go through the worker loop).
    """
    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")

    # Reviewer approves row 2000
    db.append(_tooth_row(2000))
    db.update_rows({"2000": {"meta_approved": "True", "Notes": "reviewer note"}})

    # Worker inserts new rows for a different paper (via append_many / INSERT OR IGNORE)
    db.upsert_paper("h1", filename="new.pdf", pdf_path="/new.pdf", status="ingesting")
    db.append_many([_tooth_row(2001), _tooth_row(2002)], paper_hash="h1")
    db.mark_paper_ready("h1", n_teeth=2)

    # Reviewed row must be completely untouched
    reviewed = next(r for r in db.read_all() if r["Tooth_ID"] == "2000")
    assert reviewed["meta_approved"] == "True"
    assert reviewed["Notes"] == "reviewer note"

    # New rows are present
    all_ids = {r["Tooth_ID"] for r in db.read_all()}
    assert "2001" in all_ids
    assert "2002" in all_ids


# Test 4: quota hit -> paper stays 'ingesting'


def test_quota_hit_leaves_paper_ingesting(tmp_path):
    from shark_teeth.pdf_ingestion import CheckpointError

    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")
    worker = _make_worker(tmp_path, db)
    worker.watch_dir.mkdir(parents=True, exist_ok=True)

    _make_pdf(worker.watch_dir / "paper.pdf")

    mock_ingest = MagicMock(side_effect=CheckpointError("daily quota exhausted"))

    with patch("shark_teeth.worker.ingest_paper", mock_ingest):
        worker.run_once()

    papers = db.list_papers()
    assert len(papers) == 1
    assert papers[0]["status"] == "ingesting"  # not 'failed'


# Test 5: half-ingested paper not surfaced as ready


def test_half_ingested_paper_not_ready(tmp_path):
    from shark_teeth.pdf_ingestion import CheckpointError

    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")
    worker = _make_worker(tmp_path, db)
    worker.watch_dir.mkdir(parents=True, exist_ok=True)

    _make_pdf(worker.watch_dir / "paper.pdf")

    # Simulate partial ingest: quota hits after some rows are written
    # The worker writes rows via ingest_paper's checkpoint, then raises
    def partial_ingest(*args, **kwargs):
        # Write one row directly to simulate checkpoint behaviour
        db.append(_tooth_row(2000), paper_hash=kwargs.get("paper_hash"))
        raise CheckpointError("quota")

    with patch("shark_teeth.worker.ingest_paper", side_effect=partial_ingest):
        worker.run_once()

    papers = db.list_papers()
    assert papers[0]["status"] == "ingesting"  # NOT 'ready'

    # The partial row is in the DB
    assert len(db.read_all()) == 1


# Excluded teeth not counted toward ready n_teeth


def test_excluded_teeth_not_counted(tmp_path):
    db = QueueDB(tmp_path / "q.db", csv_path=tmp_path / "q.csv")
    worker = _make_worker(tmp_path, db)
    worker.watch_dir.mkdir(parents=True, exist_ok=True)

    _make_pdf(worker.watch_dir / "paper.pdf")
    rows = [
        _tooth_row(2000, excluded=False),
        _tooth_row(2001, excluded=True),
        _tooth_row(2002, excluded=True),
    ]

    with patch("shark_teeth.worker.ingest_paper", _stub_ingest_paper(rows=rows)):
        worker.run_once()

    papers = db.list_papers()
    assert papers[0]["n_teeth"] == 1  # only non-excluded
