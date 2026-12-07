"""Calibrated Tier 2 detection report that fixes three alignment and counting defects of
the first Tier 2 harness.

It reports against the frozen queue.db and stamps its fingerprint.

  1. Exact-preferring, one-to-one alignment.
     The shipped `_align_paper` breaks on the first specimen match (exact OR
     fuzzy), so a fuzzy hit can consume a pipeline row that an exact human
     should have claimed, under-counting exact, over-counting fuzzy.  Here we
     resolve ALL exact matches first, then fuzzy on what remains.

  2. Headline recall/precision on RELIABLE pairs only.
     Reliable = exact specimen match (identical normalised catalogue number,
     same paper).  Fuzzy (≥90% ratio) pairs are reported separately and
     EXCLUDED from the headline: on serial numbers like NNPM 2588-20 vs
     NNPM 2588-21 the ≥90% rule fires between DIFFERENT physical teeth.

  3. Miss attribution against the vision cache.
     For every unmatched human tooth we check whether its specimen was in fact
     EXTRACTED by the frozen run (present in the cached extractor output for the
     paper) but is now ABSENT from queue.db -> that is queue DATA-LOSS from
     ID reuse, not a detection failure.  Remaining misses are split into
     caption-gap (specimen only in prose) / extraction / no-text.

Read-only: no Gemini calls, no writes to queue.db or the cache.

  python -m validate.calibrated_tier2 --out trace_output
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pymupdf as fitz

from shark_teeth.metadata_extractor import find_captions
from shark_teeth.pdf_ingestion import _extract_text
from shark_teeth.queue_db import QueueDB
from shark_teeth.vision_cache import VisionCache, compound_hash

from rapidfuzz import fuzz

from validate.alignment import canonical_paper
from validate.tier0 import compute_freeze


def strict_spec(s: str) -> str:
    """Reliable specimen key: strip periods AND internal spaces, uppercase.
    Fixes the shipped `_norm_specimen`, which keeps spaces so 'IRSNB P6335'
    (ground truth) != 'IRSNB P 6335' (extracted) and 8 correct Halter matches
    are demoted to fuzzy. Hyphenated serials (NNPM 2588-20 vs -21) stay distinct."""
    return (s or "").upper().replace(".", "").replace(" ", "")


# (canonical paper key -> PDF path for cache/caption reconstruction)
TEST_PDFS = {
    "halter_1995": "test_materials/Halter, 1995.pdf",
    "thies_1981": "test_materials/Thies, 1981.pdf",
    "vullo_2005": "test_materials/Vullo, 2005.pdf",
    "sokolskyi_guinot_2021": "test_materials/Sokolskyi & Guinot, 2021.pdf",
}


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes"}


def _bounded_spec_in(spec: str, text: str) -> bool:
    core = (spec or "").strip()
    if not core:
        return False
    esc = re.escape(core).replace(r"\ ", r"\s*")
    return re.search(esc + r"(?![0-9])", text) is not None


def load_gt(path: Path) -> dict[str, list[dict]]:
    by_paper: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            by_paper.setdefault(canonical_paper(r.get("Reference", "")), []).append(r)
    return by_paper


def load_pipeline(db_path: Path) -> dict[str, list[dict]]:
    by_paper: dict[str, list[dict]] = {}
    for r in QueueDB(db_path).read_all():
        if _truthy(r.get("meta_excluded")):
            continue
        by_paper.setdefault(canonical_paper(r.get("meta_source_pdf", "")), []).append(r)
    return by_paper


def align_exact_first(hrows: list[dict], prows: list[dict]):
    """One-to-one, exact-before-fuzzy on the STRICT specimen key.

    Reliable = identical strict key. Fuzzy = rapidfuzz ratio >=90 on the strict
    key but NOT identical (reported separately, excluded from headline).
    Returns (exact, fuzzy, h_only, p_only)."""
    used_p: set[int] = set()
    used_h: set[int] = set()
    exact, fuzzy = [], []
    # Pass 1: strict-identical
    for hi, h in enumerate(hrows):
        hk = strict_spec(h.get("Specimen") or "")
        if not hk:
            continue
        for pi, p in enumerate(prows):
            if pi in used_p:
                continue
            if strict_spec(p.get("Specimen") or "") == hk:
                exact.append((h, p))
                used_h.add(hi)
                used_p.add(pi)
                break
    # Pass 2: fuzzy on remaining
    for hi, h in enumerate(hrows):
        if hi in used_h:
            continue
        hk = strict_spec(h.get("Specimen") or "")
        if not hk:
            continue
        for pi, p in enumerate(prows):
            if pi in used_p:
                continue
            pk = strict_spec(p.get("Specimen") or "")
            if pk and pk != hk and fuzz.ratio(hk, pk) >= 90:
                fuzzy.append((h, p))
                used_h.add(hi)
                used_p.add(pi)
                break
    h_only = [h for hi, h in enumerate(hrows) if hi not in used_h]
    p_only = [p for pi, p in enumerate(prows) if pi not in used_p]
    return exact, fuzzy, h_only, p_only


def cached_specimens_for_paper(pdf: str, cache: VisionCache) -> set[str]:
    """Every specimen the frozen extractor emitted for this paper (normalised),
    reconstructed from the vision cache. Used to detect queue data-loss."""
    p = Path(pdf)
    if not p.exists():
        return set()
    doc = fitz.open(pdf)
    full_text = _extract_text(doc, None)
    context = full_text[:3000].replace("\n", " ")
    specs: set[str] = set()
    for c in find_captions(doc):
        for ver in (b"v3", b"v2", b"v1"):
            r = cache.get(
                compound_hash(c["text"].encode(), context.encode(), ver),
                "extract_caption",
            )
            if r:
                for it in r:
                    s = strict_spec(str(it.get("Specimen") or ""))
                    if s:
                        specs.add(s)
                break
    return specs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="queue.db")
    ap.add_argument("--cache", default="review_data/vision_cache.db")
    ap.add_argument("--gt", default="test_materials/ground_truth.tsv")
    ap.add_argument("--out", default="trace_output")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze = compute_freeze()
    gt = load_gt(Path(args.gt))
    pipe = load_pipeline(Path(args.db))
    cache = VisionCache(args.cache)
    # Every specimen present ANYWHERE in the queue (all papers, incl. excluded).
    # Data-loss = extracted (in cache) AND absent from this whole set.
    all_queue_specs = {
        strict_spec(r.get("Specimen") or "") for r in QueueDB(Path(args.db)).read_all()
    } - {""}

    L: list[str] = []

    def w(s=""):
        L.append(s)

    w("# Calibrated Tier-2 Detection Report")
    w()
    w(f"Pipeline fingerprint (frozen src): `{freeze.fingerprint}`  ")
    w(f"Queue: `{args.db}`  |  ground truth: `{args.gt}`  ")
    w()
    w(
        "**Headline recall/precision are computed on EXACT specimen matches only.** "
        "Fuzzy (≥90% ratio) pairs are listed separately and excluded — on serial "
        "catalogue numbers the fuzzy rule matches *different* teeth. Every unmatched "
        "human tooth is cross-checked against the vision cache to separate queue "
        "**data-loss** (extracted then clobbered by Tooth_ID reuse) from true misses."
    )
    w()

    tot = dict(
        human=0,
        pexact=0,
        pfuzzy=0,
        ponly=0,
        dataloss=0,
        capgap=0,
        extract=0,
        notext=0,
        unattr=0,
        pipeline=0,
    )

    rows_out = []
    detail_blocks = []
    for paper in sorted(TEST_PDFS):
        hrows = gt.get(paper, [])
        prows = pipe.get(paper, [])
        exact, fuzzy, h_only, p_only = align_exact_first(hrows, prows)
        pdf = TEST_PDFS[paper]
        cached = cached_specimens_for_paper(pdf, cache) if Path(pdf).exists() else set()
        full_text = _extract_text(fitz.open(pdf), None) if Path(pdf).exists() else ""
        caps = find_captions(fitz.open(pdf)) if Path(pdf).exists() else []

        # attribute each unmatched human tooth
        text_available = bool(full_text.strip())  # False for scanned PDFs (no OCR here)
        dataloss = capgap = extract = notext = unattr = 0
        miss_rows = []
        for h in h_only:
            hs = (h.get("Specimen") or "").strip()
            hsn = strict_spec(hs)
            in_cap = any(_bounded_spec_in(hs, c["text"]) for c in caps)
            in_text = _bounded_spec_in(hs, full_text)
            if hsn and hsn in cached and hsn not in all_queue_specs:
                cat = "DATA-LOSS (extracted, absent from entire queue)"
                dataloss += 1
            elif not text_available:
                cat = "unattributed (scanned; needs OCR trace)"
                unattr += 1
            elif in_cap:
                cat = "extraction (in a caption, not emitted)"
                extract += 1
            elif in_text:
                cat = "caption-gap (specimen only in prose)"
                capgap += 1
            else:
                cat = "no-specimen-in-text"
                notext += 1
            miss_rows.append(
                (
                    h.get("Tooth_ID", ""),
                    h.get("Species", ""),
                    hs,
                    h.get("Figure", "") or "—",
                    cat,
                )
            )

        n_h = len(hrows)
        recall = len(exact) / n_h if n_h else float("nan")
        denom_p = len(exact) + len(p_only)
        prec = len(exact) / denom_p if denom_p else float("nan")
        rows_out.append(
            [
                paper,
                n_h,
                len(prows),
                len(exact),
                len(fuzzy),
                len(p_only),
                dataloss,
                capgap,
                extract,
                notext,
                unattr,
                f"{recall:.0%}" if n_h else "—",
                f"{prec:.0%}" if denom_p else "—",
            ]
        )
        tot["human"] += n_h
        tot["pexact"] += len(exact)
        tot["pfuzzy"] += len(fuzzy)
        tot["ponly"] += len(p_only)
        tot["dataloss"] += dataloss
        tot["capgap"] += capgap
        tot["extract"] += extract
        tot["notext"] += notext
        tot["unattr"] += unattr
        tot["pipeline"] += len(prows)

        # per-paper miss detail
        db = ["", f"### {paper} — {len(h_only)} unmatched human teeth", ""]
        db.append("| H Tooth_ID | Species | Specimen | Figure | attributed stage |")
        db.append("|-----------|---------|----------|--------|------------------|")
        for tid, sp, spec, fig, cat in miss_rows:
            db.append(f"| {tid} | {sp} | {spec} | {fig} | {cat} |")
        detail_blocks.append("\n".join(db))

    w("## Headline (exact-only) by paper")
    w()
    w(
        "| Paper | Human | Pipeline | **Exact** | fuzzy(excl) | pipeline-only | data-loss | caption-gap | extraction | no-text | scanned? | Recall | Prec |"
    )
    w(
        "|-------|------|---------|-----------|-------------|---------------|-----------|-------------|------------|---------|----------|--------|------|"
    )
    for r in rows_out:
        w("| " + " | ".join(str(x) for x in r) + " |")
    rc = tot["pexact"] / tot["human"] if tot["human"] else float("nan")
    pc = (
        tot["pexact"] / (tot["pexact"] + tot["ponly"])
        if (tot["pexact"] + tot["ponly"])
        else float("nan")
    )
    w(
        f"| **TOTAL** | {tot['human']} | {tot['pipeline']} | **{tot['pexact']}** | "
        f"{tot['pfuzzy']} | {tot['ponly']} | {tot['dataloss']} | {tot['capgap']} | "
        f"{tot['extract']} | {tot['notext']} | {tot['unattr']} | **{rc:.0%}** | **{pc:.0%}** |"
    )
    w()
    w(
        f"**Calibrated headline recall = {tot['pexact']}/{tot['human']} = {rc:.0%}** "
        f"(exact specimen matches only).  The shipped harness reported 42.5% by "
        f"counting {tot['pfuzzy']} fuzzy pairs as matches."
    )
    w()
    w("### What the misses actually are")
    w()
    w(
        f"- **Queue data-loss:** {tot['dataloss']} teeth were extracted by the frozen "
        f"run (present in the vision cache) but are ABSENT from queue.db — destroyed "
        f"by Tooth_ID reuse across re-ingestions, not a detection failure."
    )
    w(
        f"- **Caption-gap (Pile B):** {tot['capgap']} teeth live only in prose "
        f"species-account paragraphs the caption regex never sees."
    )
    w(
        f"- **Extraction:** {tot['extract']} tooth/teeth are inside a detected caption "
        f"but were not emitted as rows."
    )
    w(
        f"- **No specimen in text:** {tot['notext']} (specimen absent from the "
        f"extracted text of a born-digital PDF)."
    )
    w(
        f"- **Unattributed (scanned):** {tot['unattr']} — Halter 1995 and Thies 1981 "
        f"have no born-digital text layer, so this read-only trace cannot re-OCR them; "
        f"their misses need an OCR-enabled trace to attribute. (Thies is the known "
        f"broken-font case; Halter is a scan.)"
    )
    w()
    w("\n".join(detail_blocks))

    out = out_dir / "calibrated_tier2.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")
    print(
        f"Calibrated headline recall (exact-only): {tot['pexact']}/{tot['human']} = {rc:.0%}"
    )
    print(
        f"  fuzzy excluded: {tot['pfuzzy']}  data-loss: {tot['dataloss']}  "
        f"caption-gap: {tot['capgap']}  extraction: {tot['extract']}  no-text: {tot['notext']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
