"""Ingests every PDF in papers/ that is not yet in review_queue.csv, running several
papers in parallel overnight.

Each subprocess gets a fair share of the requests-per-minute quota so the total stays
within the paid-tier limit. Progress is logged to batch_run.log.
"""

import csv
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PAPERS_DIR = Path("papers")
QUEUE_CSV = Path("review_queue.csv")
LOG_FILE = Path("batch_run.log")
TIMEOUT_SEC = 1200  # 20 min per paper, parallel workers at 125 RPM need more headroom
RPM = 500
MAX_WORKERS = 4
WORKER_RPM = max(1, RPM // MAX_WORKERS)  # each worker's fair share
OCCURRENCES = Path("-Shark occurrences - Sheet1.csv")

_log_lock = threading.Lock()


def already_done() -> set[str]:
    """
    Papers that are truly finished and need no further processing:
    - At least one row in the CSV (partial ingestions are retried, VisionCache picks up)
    - OR logged as OK with 0 rows (genuinely empty paper: no captions, all skipped)
    SKIP/PARTIAL/ERROR/TIMEOUT entries are NOT in this set so they get retried.
    """
    done = set()
    if QUEUE_CSV.exists():
        with QUEUE_CSV.open() as f:
            for r in csv.DictReader(f):
                pdf = os.path.basename(r.get("meta_source_pdf", ""))
                if pdf:
                    done.add(pdf)
    # Only treat explicit zero-row OK completions as done (not errors)
    if LOG_FILE.exists():
        for line in LOG_FILE.read_text().splitlines():
            # "OK | paper.pdf | +0 rows", genuinely empty paper
            if "| +0 rows" in line and line.split("]")[-1].strip().startswith("OK"):
                parts = line.split("|")
                if len(parts) >= 2:
                    done.add(parts[1].strip())
    return done


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with _log_lock:
        print(line, flush=True)
        with LOG_FILE.open("a") as f:
            f.write(line + "\n")


def run_paper(pdf: Path) -> tuple[str, int, float]:
    """
    Run ingest_paper in a subprocess.
    Returns (status, rows_added, elapsed_sec).
    Row count is parsed from subprocess stdout to avoid CSV race conditions.
    """
    t0 = time.monotonic()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "shark_teeth.pdf_ingestion",
                pdf.name,
                "--queue",
                str(QUEUE_CSV),
                "--output-dir",
                "review_data",
                "--rpm",
                str(WORKER_RPM),
                *(["--occurrences", str(OCCURRENCES)] if OCCURRENCES.exists() else []),
            ],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT", 0, time.monotonic() - t0
    except Exception as e:
        return f"CRASH:{e}", 0, time.monotonic() - t0

    elapsed = time.monotonic() - t0

    # Parse row count from stdout ("Rows:       42"), avoids CSV race conditions
    delta = 0
    for line in (result.stdout or "").splitlines():
        if line.strip().startswith("Rows:"):
            try:
                delta = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            break

    if result.returncode != 0:
        last_err = (
            (result.stderr or "").strip().splitlines()[-1]
            if result.stderr
            else "unknown"
        )
        return f"ERROR:{last_err}", delta, elapsed

    return "OK", delta, elapsed


def main() -> None:
    all_pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    done = already_done()
    remaining = [p for p in all_pdfs if p.name not in done]

    log(
        f"START — {len(all_pdfs)} papers total, {len(done)} already done, "
        f"{len(remaining)} to process  (workers={MAX_WORKERS}, rpm/worker={WORKER_RPM})"
    )

    errors: list[str] = []
    paper_times: list[float] = []
    t_batch_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_to_pdf = {pool.submit(run_paper, pdf): pdf for pdf in remaining}
        completed = 0
        for future in as_completed(future_to_pdf):
            pdf = future_to_pdf[future]
            completed += 1
            try:
                status, delta, elapsed = future.result()
            except Exception as e:
                status, delta, elapsed = f"CRASH:{e}", 0, 0.0

            paper_times.append(elapsed)
            progress = f"[{completed}/{len(remaining)}]"

            if status == "OK":
                log(f"OK | {pdf.name} | +{delta} rows | {elapsed:.1f}s  {progress}")
            elif status == "TIMEOUT":
                log(
                    f"TIMEOUT | {pdf.name} | +{delta} rows (partial) | {elapsed:.1f}s  {progress}"
                )
                errors.append(pdf.name)
            elif delta > 0:
                log(
                    f"PARTIAL | {pdf.name} | +{delta} rows | {elapsed:.1f}s | {status}  {progress}"
                )
                errors.append(pdf.name)
            else:
                log(
                    f"ERROR | {pdf.name} | 0 rows | {elapsed:.1f}s | {status}  {progress}"
                )
                errors.append(pdf.name)

    total_elapsed = time.monotonic() - t_batch_start
    avg_time = sum(paper_times) / len(paper_times) if paper_times else 0
    log(
        f"DONE — {len(remaining)} papers | total {total_elapsed / 60:.1f}min | "
        f"avg {avg_time:.1f}s/paper | workers={MAX_WORKERS} | errors={len(errors)}"
    )
    if errors:
        log(f"ERRORS ({len(errors)}): {', '.join(errors)}")
    else:
        log("All papers completed without errors.")


if __name__ == "__main__":
    main()
