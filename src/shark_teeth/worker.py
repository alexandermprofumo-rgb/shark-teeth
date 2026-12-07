"""Watches a folder for new paper PDFs and ingests each one into the queue in the
background.

Paper lifecycle in the papers table
-------------------------------------
  discovered → ingesting → ready
                         → failed   (unexpected error; manual restart needed)

On quota exhaustion (CheckpointError) the paper stays "ingesting" and will
be resumed on the next run, no data is lost.

Usage
-----
    python -m shark_teeth.worker              # uses .env for config
    python -m shark_teeth.worker --help
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import time
from datetime import datetime, UTC
from pathlib import Path

from dotenv import load_dotenv

from shark_teeth.gemini_client import GeminiClient
from shark_teeth.pdf_ingestion import ingest_paper, CheckpointError
from shark_teeth.queue_db import QueueDB
from shark_teeth.vision_cache import VisionCache

load_dotenv()
log = logging.getLogger(__name__)


# File hashing


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of file contents. ~1 MB chunks to keep memory flat."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# Worker


class IngestionWorker:
    """
    Watches *watch_dir* for PDF files and ingests new ones into *db*.

    Parameters
    ----------
    watch_dir:      Directory to scan for PDFs (e.g. papers/).
    db:             QueueDB instance shared with the review app.
    client:         GeminiClient for API calls.
    output_dir:     Root for per-paper review_data output.
    poll_interval:  Seconds between directory scans.
    cache:          VisionCache; defaults to output_dir/../vision_cache.db.
    occ_matcher:    Optional OccurrenceMatcher for PBDB candidates.
    """

    def __init__(
        self,
        watch_dir: Path,
        db: QueueDB,
        client: GeminiClient,
        output_dir: Path,
        poll_interval: float = 30.0,
        cache: VisionCache | None = None,
        occ_matcher=None,
    ) -> None:
        self.watch_dir = watch_dir
        self.db = db
        self.client = client
        self.output_dir = output_dir
        self.poll_interval = poll_interval
        self.cache = cache or VisionCache(output_dir / "vision_cache.db")
        self.occ_matcher = occ_matcher

    def run(self) -> None:
        log.info(
            "Worker started — watching %s every %gs",
            self.watch_dir,
            self.poll_interval,
        )
        while True:
            try:
                self._scan_once()
            except Exception as exc:
                log.error("Unexpected scan error: %s", exc, exc_info=True)
            time.sleep(self.poll_interval)

    def run_once(self) -> None:
        """Single scan pass, useful for testing."""
        self._scan_once()

    # Internal

    def _scan_once(self) -> None:
        pdfs = sorted(self.watch_dir.glob("*.pdf"))
        if not pdfs:
            return
        log.debug("Scanning %d PDF(s) in %s", len(pdfs), self.watch_dir)
        for pdf in pdfs:
            self._handle_pdf(pdf)

    def _handle_pdf(self, pdf: Path) -> None:
        h = sha256_file(pdf)
        paper = self.db.get_paper(h)

        if paper is None:
            log.info("New paper detected: %s", pdf.name)
            self.db.upsert_paper(
                h,
                filename=pdf.name,
                pdf_path=str(pdf),
                status="ingesting",
                discovered_at=_now(),
            )
            self._run_paper(pdf, h)

        elif paper["status"] == "ingesting":
            log.info("Resuming interrupted paper: %s", pdf.name)
            self._run_paper(pdf, h)

        elif paper["status"] in ("ready", "failed"):
            pass  # nothing to do

    def _run_paper(self, pdf: Path, paper_hash: str) -> None:
        out = self.output_dir / pdf.stem
        try:
            result = ingest_paper(
                pdf_path=pdf,
                queue=self.db,
                client=self.client,
                output_dir=out,
                occ_matcher=self.occ_matcher,
                cache=self.cache,
                paper_hash=paper_hash,
            )
            if (
                result.errors
                and not result.rows
                and not any("already processed" in e for e in result.errors)
            ):
                # Real errors with no output
                err_str = "; ".join(result.errors)
                log.error("Paper %s failed: %s", pdf.name, err_str)
                self.db.upsert_paper(paper_hash, status="failed", error=err_str)
                return

            # Count non-excluded teeth that belong to this paper
            n_ready = sum(1 for r in result.rows if not r.meta_excluded)
            self.db.mark_paper_ready(paper_hash, n_ready)
            log.info("Paper %s ready: %d non-excluded tooth/teeth", pdf.name, n_ready)

        except CheckpointError as exc:
            # Quota exhausted, leave as ingesting so next run resumes
            log.warning(
                "Quota hit for %s — checkpointed, restart to resume. (%s)",
                pdf.name,
                exc,
            )
            # Status stays 'ingesting', no update needed

        except Exception as exc:
            log.error("Unexpected error ingesting %s: %s", pdf.name, exc, exc_info=True)
            self.db.upsert_paper(paper_hash, status="failed", error=str(exc))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# CLI entry point

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Continuous PDF ingestion worker")
    parser.add_argument(
        "--watch-dir",
        default=os.getenv("PAPERS_DIR", "papers"),
        help="Directory to watch for new PDFs (default: papers/)",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("QUEUE_DB_PATH", "queue.db"),
        help="Path to the SQLite queue database",
    )
    parser.add_argument(
        "--csv",
        default=os.getenv("REVIEW_QUEUE_PATH", "review_queue.csv"),
        help="Path to the CSV sidecar",
    )
    parser.add_argument(
        "--output-dir",
        default=os.getenv("REVIEW_DATA_DIR", "review_data"),
        help="Root directory for per-paper output",
    )
    parser.add_argument(
        "--poll",
        type=float,
        default=float(os.getenv("WORKER_POLL_INTERVAL", "30")),
        help="Seconds between directory scans (default: 30)",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=float(os.getenv("WORKER_RPM", "10")),
        help="Max Gemini requests per minute",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log API calls without spending quota",
    )
    parser.add_argument(
        "--occurrences",
        default=os.getenv("OCCURRENCES_CSV"),
        help="Path to PBDB occurrences CSV",
    )
    args = parser.parse_args()

    watch_dir = Path(args.watch_dir)
    watch_dir.mkdir(parents=True, exist_ok=True)

    db = QueueDB(db_path=args.db, csv_path=args.csv)
    client = GeminiClient(dry_run=args.dry_run, rpm_limit=args.rpm)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    occ = None
    if args.occurrences:
        from shark_teeth.occurrence_matcher import OccurrenceMatcher

        occ = OccurrenceMatcher(args.occurrences)

    worker = IngestionWorker(
        watch_dir=watch_dir,
        db=db,
        client=client,
        output_dir=output_dir,
        poll_interval=args.poll,
        occ_matcher=occ,
    )
    worker.run()
