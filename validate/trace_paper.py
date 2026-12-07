"""Traces each tooth of one paper through the frozen pipeline, without Gemini calls or
state changes, to show which stage lost or changed it.

Reconstructs the FROZEN pipeline's actual behaviour for a single paper WITHOUT
running any Gemini call and WITHOUT mutating any state:

  * captions come from find_captions() (pure pymupdf + regex, deterministic)
  * ingest_progress + parsed rows come from the real queue.db / vision_cache.db
  * raw Gemini responses are pulled back out of the vision cache by content hash

For every ground-truth (human) tooth it attributes the outcome to a pipeline
STAGE, caption-finding / extraction / alignment / crop, instead of guessing
from aggregate numbers.  For every pipeline tooth it shows the caption span it
came from, the raw extractor response, the parsed fields, and the crop decision.

Usage:
  python -m validate.trace_paper "test_materials/Sokolskyi & Guinot, 2021.pdf"       --out trace_output

Nothing here writes to queue.db, the vision cache, or src/shark_teeth.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pymupdf as fitz

from shark_teeth.metadata_extractor import find_captions
from shark_teeth.pdf_ingestion import _extract_text, detect_scanned
from shark_teeth.queue_db import QueueDB
from shark_teeth.vision_cache import VisionCache, compound_hash

from validate.alignment import canonical_paper, _norm_specimen, _specimens_match_type


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes"}


def load_gt(path: Path, paper_canon: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if canonical_paper(r.get("Reference", "")) == paper_canon:
                rows.append(r)
    return rows


def load_pipeline(db_path: Path, paper_canon: str) -> list[dict]:
    db = QueueDB(db_path)
    return [
        r
        for r in db.read_all()
        if canonical_paper(r.get("meta_source_pdf", "")) == paper_canon
    ]


def reconstruct_extract(caption_text: str, context: str, cache: VisionCache):
    """Pull the frozen run's raw extractor response for a caption from cache."""
    for ver in (b"v3", b"v2", b"v1"):
        h = compound_hash(caption_text.encode(), context.encode(), ver)
        r = cache.get(h, "extract_caption")
        if r is not None:
            return r, ver.decode()
    return None, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--db", default="queue.db")
    ap.add_argument("--cache", default="review_data/vision_cache.db")
    ap.add_argument("--gt", default="test_materials/ground_truth.tsv")
    ap.add_argument("--out", default="trace_output")
    args = ap.parse_args(argv)

    pdf = args.pdf
    paper_canon = canonical_paper(pdf)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf)
    scanned = detect_scanned(doc)
    full_text = _extract_text(doc, None)
    context = full_text[:3000].replace("\n", " ")
    caps = find_captions(doc)

    cache = VisionCache(args.cache)

    gt = load_gt(Path(args.gt), paper_canon)
    prows = load_pipeline(Path(args.db), paper_canon)

    # Reconstruct the frozen extractor response for every caption (content-keyed,
    # so immune to Tooth_ID drift), and map each CURRENT pipeline row to the caption
    # whose extractor output contains its specimen. ingest_progress is NOT trusted:
    # its tooth_ids predate the last re-ingest and cross-wire to other papers.
    extract_by_cap: dict[int, list] = {}
    for c in caps:
        r, _ver = reconstruct_extract(c["text"], context, cache)
        if r is not None:
            extract_by_cap[c["index"]] = r
    cap_by_idx = {c["index"]: c for c in caps}

    def _bounded_spec_in(spec: str, text: str) -> bool:
        """True if specimen number appears as a bounded token (not a prefix of a
        longer catalogue number) in text."""
        core = (spec or "").strip()
        if not core:
            return False
        esc = re.escape(core).replace(r"\ ", r"\s*")
        return re.search(esc + r"(?![0-9])", text) is not None

    def _row_caption(pr: dict):
        """Which caption did this pipeline row come from? Match its specimen against
        each caption's extractor output; fall back to specimen-in-caption-text."""
        spn = _norm_specimen(pr.get("Specimen", "") or "")
        if spn:
            for cidx, items in extract_by_cap.items():
                if any(
                    _norm_specimen(str(it.get("Specimen") or "")) == spn for it in items
                ):
                    return cidx
            for c in caps:
                if _bounded_spec_in(pr.get("Specimen", ""), c["text"]):
                    return c["index"]
        return None

    row_to_cap = {str(pr["Tooth_ID"]): _row_caption(pr) for pr in prows}

    L: list[str] = []

    def w(s=""):
        L.append(s)

    w(f"# Per-tooth trace — {Path(pdf).name}")
    w()
    w(f"Paper canonical key: `{paper_canon}`  ")
    w(f"Frozen queue.db: `{args.db}`  |  vision cache: `{args.cache}`  ")
    w(f"PDF pages: {len(doc)}  |  detected as scanned: {scanned}  ")
    w(
        f"Ground-truth (human) teeth: **{len(gt)}**  |  pipeline rows: **{len(prows)}** "
        f"({sum(1 for r in prows if not _truthy(r.get('meta_excluded')))} non-excluded)  "
    )
    w()
    w(
        "_All data reconstructed read-only from the frozen run. No Gemini calls, no writes._"
    )
    w()

    # Part A, caption inventory
    w("## A. Caption inventory (what the pipeline's caption model actually saw)")
    w()
    w(
        "`find_captions()` is a regex over text blocks that begin with "
        "`Fig./Plate/Abb./Taf. <n>`. Anything the authors describe only in prose "
        "species-account paragraphs is invisible to it."
    )
    w()
    w(
        "_'Rows produced' is derived by content (specimen match to the cached "
        "extractor output), not the stale `ingest_progress` tooth_ids._"
    )
    w()
    w(
        "| cap idx | page | label | current rows produced (Tooth_IDs) | caption text (first 110 chars) |"
    )
    w(
        "|--------|------|-------|-----------------------------------|--------------------------------|"
    )
    for c in caps:
        ids = [tid for tid, ci in row_to_cap.items() if ci == c["index"]]
        n_extract = len(extract_by_cap.get(c["index"], []))
        txt = c["text"][:110].replace("\n", " ").replace("|", "\\|")
        w(
            f"| {c['index']} | {c['page']} | {c['label']} | "
            f"{', '.join(sorted(ids, key=int)) if ids else '—'} "
            f"(extractor emitted {n_extract}) | {txt} |"
        )
    w()

    # Part B, ground truth, attributed to a failure stage
    w("## B. Ground-truth teeth → outcome, attributed to a pipeline stage")
    w()
    w(
        "For each human tooth we locate its specimen number and figure reference in "
        "the frozen artefacts to decide *where* the pipeline diverged:"
    )
    w()
    w(
        "- **reliable match (exact)** — a pipeline row carries the *identical* "
        "normalised specimen number. Trustworthy without human review."
    )
    w(
        "- **fuzzy-collision** — the ≥90%-ratio rule fires, but the pipeline row's "
        "specimen is a *different* catalogue number. On serial numbers like "
        "`NNPM 2588-20` vs `NNPM 2588-21` the differing suffix is <10% of the "
        "string, so fuzzy fires between distinct teeth. **Counted as spurious, not "
        "a match.** The actual pipeline specimen is shown so the collision is visible."
    )
    w(
        "- **miss: caption-gap** — specimen appears in the paper text but NOT inside "
        "any detected caption block → the tooth lives in prose; caption model never saw it."
    )
    w(
        "- **miss: extraction** — specimen IS inside a detected caption block, but no "
        "pipeline row was produced for it → extractor dropped it."
    )
    w(
        "- **miss: no-specimen-in-text** — specimen string not found anywhere in the "
        "extracted text (OCR/encoding gap or specimen only in a table/plate)."
    )
    w()

    # index: which caption block (if any) contains each specimen string

    w(
        "| H Tooth_ID | Species | Specimen | Figure (GT) | outcome | pipeline id | pipeline specimen | note |"
    )
    w(
        "|-----------|---------|----------|-------------|---------|-------------|-------------------|------|"
    )
    stage_counts: dict[str, int] = {}
    unrecovered_stage: dict[str, int] = {}
    for h in sorted(gt, key=lambda r: r.get("Specimen", "")):
        h_spec = (h.get("Specimen") or "").strip()
        # find an EXACT specimen match first, then a fuzzy hit (kept separate)
        exact_pr = fuzzy_pr = None
        for pr in prows:
            mt = _specimens_match_type(h_spec, pr.get("Specimen", "") or "")
            if mt == "exact":
                exact_pr = pr
                break
            if mt == "fuzzy" and fuzzy_pr is None:
                fuzzy_pr = pr
        # Underlying stage for every non-exact tooth: where did the pipeline lose it?
        # Bounded matching so "NNPM 391-2" does not spuriously match "NNPM 391-21".
        in_caption = next(
            (c["index"] for c in caps if _bounded_spec_in(h_spec, c["text"])), None
        )
        in_text = _bounded_spec_in(h_spec, full_text)
        if in_caption is not None:
            stage = f"extraction (in caption block {in_caption})"
        elif in_text:
            stage = "caption-gap (specimen only in prose)"
        else:
            stage = "no-specimen-in-text (OCR/table/plate)"

        pid = pspec = note = ""
        if exact_pr is not None:
            outcome = "reliable match (exact)"
            pid = str(exact_pr["Tooth_ID"])
            pspec = exact_pr.get("Specimen", "")
        elif fuzzy_pr is not None:
            outcome = "fuzzy-collision"
            pid = str(fuzzy_pr["Tooth_ID"])
            pspec = fuzzy_pr.get("Specimen", "")
            note = f"different catalogue no.; true stage: {stage}"
        else:
            outcome = "miss"
            note = f"true stage: {stage}"
        stage_counts[outcome] = stage_counts.get(outcome, 0) + 1
        if outcome != "reliable match (exact)":
            unrecovered_stage[stage] = unrecovered_stage.get(stage, 0) + 1
        w(
            f"| {h.get('Tooth_ID', '')} | {h.get('Species', '')} | {h_spec} | "
            f"{h.get('Figure', '') or '—'} | {outcome} | {pid or '—'} | {pspec or '—'} | {note} |"
        )
    w()
    w("**Outcome tally (ground-truth basis):**")
    w()
    for k, v in sorted(stage_counts.items(), key=lambda x: -x[1]):
        w(f"- {k}: **{v}**")
    w()
    n_reliable = stage_counts.get("reliable match (exact)", 0)
    n_unrec = len(gt) - n_reliable
    w(
        f"> **Reliable recall (exact specimen only): {n_reliable}/{len(gt)} = "
        f"{100 * n_reliable / len(gt):.0f}%.** Every 'fuzzy-collision' row is a "
        f"*different* physical tooth wearing a similar catalogue number — spurious, not recall."
    )
    w()
    w(
        f"**Where the {n_unrec} unrecovered teeth were actually lost "
        f"(the real Pile-B signal, with fuzzy noise stripped):**"
    )
    w()
    for k, v in sorted(unrecovered_stage.items(), key=lambda x: -x[1]):
        w(f"- {k}: **{v}**")
    w()

    # Part C, pipeline rows, full trace
    w("## C. Pipeline rows → full extraction + crop trace")
    w()
    for pr in sorted(prows, key=lambda r: int(r["Tooth_ID"])):
        tid = str(pr["Tooth_ID"])
        cidx = row_to_cap.get(tid)
        excluded = _truthy(pr.get("meta_excluded"))
        w(
            f"### Pipeline Tooth_ID {tid}"
            + (
                f" — from caption {cidx} ({cap_by_idx.get(cidx, {}).get('label', '?')})"
                if cidx is not None
                else ""
            )
        )
        w()
        w(
            f"- Species: `{pr.get('Species')}`  | Specimen: `{pr.get('Specimen')}`  | "
            f"Figure: `{pr.get('Figure')}`  | View: `{pr.get('View')}`  | "
            f"Jaw/Side: `{pr.get('Jaw')}`/`{pr.get('Side')}`  | Mirrored: `{pr.get('Mirrored')}`"
        )
        w(f"- PBDB_occurrence: `{pr.get('PBDB_occurrence')}`")
        if excluded:
            w(f"- **EXCLUDED**: {pr.get('meta_exclusion_reason')}")
        w(
            f"- Crop: needs_manual=`{pr.get('meta_crop_needs_manual')}` "
            f"confidence=`{pr.get('meta_crop_confidence')}` "
            f"bbox=`{pr.get('meta_crop_bbox')}` "
            f"path=`{pr.get('meta_crop_path')}`"
        )
        if pr.get("meta_supervisor_reason"):
            w(f"- Supervisor: {pr.get('meta_supervisor_reason')}")
        # raw extractor item for this specimen (best-effort match within caption)
        raw = None
        if cidx in extract_by_cap:
            items = extract_by_cap[cidx]
            spn = _norm_specimen(pr.get("Specimen", "") or "")
            raw = next(
                (
                    it
                    for it in items
                    if _norm_specimen(str(it.get("Specimen") or "")) == spn and spn
                ),
                None,
            )
        if raw is not None:
            w()
            w("<details><summary>raw extractor response (this specimen)</summary>")
            w()
            w("```json")
            w(json.dumps(raw, indent=2, ensure_ascii=False))
            w("```")
            w("</details>")
        w()

    out = out_dir / f"trace_{paper_canon}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}  ({len(L)} lines)")
    # also emit the stage tally to stdout for quick read
    print("Ground-truth outcome tally:")
    for k, v in sorted(stage_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
