"""Ingests one paper PDF into the review queue from the command line.

Usage:
    python run_ingest.py [path/to/paper.pdf]

Reads GEMINI_API_KEY from the environment, or from .env as a fallback.
Writes rows to review_queue.csv and images to review_data/.
"""

import os
import sys
from pathlib import Path


if not os.environ.get("GEMINI_API_KEY"):
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip()
                break

if not os.environ.get("GEMINI_API_KEY"):
    sys.exit("ERROR: GEMINI_API_KEY not set. Add it to .env or export it.")


import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ingest_runner")

from shark_teeth.gemini_client import GeminiClient
from shark_teeth.pdf_ingestion import ingest_paper, CheckpointError
from shark_teeth.review_queue import ReviewQueue
from shark_teeth.vision_cache import VisionCache
from shark_teeth.occurrence_matcher import OccurrenceMatcher


ROOT = Path(__file__).parent

pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Becker et al., 2004.pdf"
queue_path = ROOT / "review_queue.csv"
data_dir = ROOT / "review_data"
cache_db = ROOT / "vision_cache.db"
occ_csv = ROOT / "-Shark occurrences - Sheet1.csv"

if not pdf_path.exists():
    sys.exit(f"ERROR: PDF not found: {pdf_path}")

log.info("PDF      : %s", pdf_path)
log.info("Queue    : %s", queue_path)
log.info("Data dir : %s", data_dir)
log.info("Cache DB : %s", cache_db)


client = GeminiClient()
queue = ReviewQueue(queue_path)
cache = VisionCache(cache_db)

occ_matcher = None
if occ_csv.exists():
    occ_matcher = OccurrenceMatcher(str(occ_csv))
    log.info("Occurrence matcher: loaded %s", occ_csv.name)
else:
    log.warning("No occurrences CSV found at %s — skipping PBDB matching", occ_csv)

log.info("Starting ingest …")
try:
    result = ingest_paper(
        pdf_path=str(pdf_path),
        queue=queue,
        client=client,
        output_dir=str(data_dir),
        occ_matcher=occ_matcher,
        cache=cache,
    )
except CheckpointError as e:
    log.warning("Quota hit — progress saved, re-run to continue: %s", e)
    sys.exit(2)

log.info("─" * 60)
log.info("Done.")
log.info("  Rows written       : %d", len(result.rows))
log.info("  Skipped (non-tooth): %d", result.n_skipped)
log.info("  Needs supervisor   : %d", result.n_supervisor)
if result.errors:
    log.warning("  Errors             : %d", len(result.errors))
    for e in result.errors:
        log.warning("    %s", e)
