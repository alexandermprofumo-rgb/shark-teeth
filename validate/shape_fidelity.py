"""Measures whether the pipeline's crop outline matches the human's digitized outline
for the same specimen, and whether it cropped the right tooth.

Answers two questions the metadata metrics can't:
  1. FIDELITY  — is the pipeline's crop outline a faithful copy of the human's
     digitized outline for the SAME specimen?
  2. IDENTITY  — did the pipeline crop the RIGHT tooth? (nearest-neighbour: is the
     correct human BMP the closest of all candidate BMPs to this crop?)

Both use a PHASE-ALIGNED Procrustes distance. The shipped shape_stats compares EFD
outlines point-by-point, which assumes the same contour starting-point/winding, so
a phase mismatch inflates the distance even for identical shapes (the confound that
made the earlier 0.42 median uninterpretable). Here we minimise Procrustes over all
cyclic shifts + reversal, so only genuine shape difference remains.

Read-only. Usage:
  python -m validate.shape_fidelity --db queue.db
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from validate.alignment import align, canonical_paper
from validate.tier2 import load_ground_truth, load_pipeline_rows_for_test_papers
from validate.shape_stats import _load_efd

_BMP_DIRS = [
    Path("test_materials/Images completed"),
    Path("test_materials/Images to process"),
]


def _resample(outline: np.ndarray, m: int = 96) -> np.ndarray:
    idx = np.linspace(0, len(outline) - 1, m).round().astype(int)
    return outline[idx]


def _procrustes(A: np.ndarray, B: np.ndarray) -> float:
    """Translation/scale/rotation-normalised Procrustes distance (fixed correspondence)."""

    def prep(P):
        P = P - P.mean(0)
        n = np.sqrt((P**2).sum())
        return P / n if n > 1e-10 else P

    A, B = prep(A), prep(B)
    U, _, Vt = np.linalg.svd(A.T @ B)
    R = Vt.T @ U.T
    return float(np.sqrt(((A @ R - B) ** 2).sum()))


def phase_aligned_dist(A: np.ndarray, B: np.ndarray, m: int = 96) -> float:
    """Min Procrustes over all cyclic shifts of A and both winding directions,
    invariant to EFD starting-point and contour orientation."""
    a = _resample(A, m)
    b = _resample(B, m)
    best = np.inf
    for cand in (a, a[::-1]):
        for s in range(m):
            d = _procrustes(np.roll(cand, s, axis=0), b)
            if d < best:
                best = d
    return best


def _bmp_path(hid: str) -> Path | None:
    for d in _BMP_DIRS:
        p = d / f"{hid}.bmp"
        if p.exists():
            return p
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="queue.db")
    ap.add_argument("--gt", default="test_materials/ground_truth.tsv")
    args = ap.parse_args(argv)

    gt = load_ground_truth(Path(args.gt))
    pipe = load_pipeline_rows_for_test_papers(Path(args.db))
    al = align(gt, pipe)
    rel = al.pairs_by_method("confirmed", "specimen-exact")

    # Candidate BMP pool: every GT tooth with a BMP on disk (morphological distractors).
    pool: dict[str, np.ndarray] = {}
    pool_paper: dict[str, str] = {}
    for r in gt:
        hid = str(r.get("Tooth_ID", ""))
        if hid in pool:
            continue
        bp = _bmp_path(hid)
        if bp is None:
            continue
        efd = _load_efd(bp)
        if efd is not None:
            pool[hid] = efd[1]
            pool_paper[hid] = canonical_paper(r.get("Reference", ""))
    print(f"BMP pool loaded: {len(pool)} human outlines")

    # For each reliable pair with a crop on disk, compute fidelity + identity rank.
    results = []
    for m in rel:
        hid = m.human_tooth_id
        cp = m.pipeline.get("meta_crop_path") or ""
        if not cp or not Path(cp).exists() or hid not in pool:
            continue
        crop = _load_efd(Path(cp))
        if crop is None:
            continue
        crop_out = crop[1]
        d_correct = phase_aligned_dist(crop_out, pool[hid])
        # rank of the correct BMP among all candidates (same-paper distractors)
        dists = []
        for cand_hid, cand_out in pool.items():
            dists.append((phase_aligned_dist(crop_out, cand_out), cand_hid))
        dists.sort()
        rank = next(i for i, (_, h) in enumerate(dists, 1) if h == hid)
        nearest_hid = dists[0][1]
        results.append(
            {
                "paper": m.paper,
                "human": hid,
                "pipe": m.pipeline_tooth_id,
                "d_correct": d_correct,
                "rank": rank,
                "nearest": nearest_hid,
                "n_pool": len(pool),
            }
        )

    if not results:
        print("No testable pairs (need pipeline crop on disk + human BMP).")
        return 0

    print(f"\nTestable pairs: {len(results)}")
    # Fidelity summary
    dc = sorted(r["d_correct"] for r in results)
    print("\n=== FIDELITY (phase-aligned Procrustes crop vs its OWN BMP) ===")
    print(
        f"  median={np.median(dc):.3f}  p90={np.percentile(dc, 90):.3f}  "
        f"min={min(dc):.3f} max={max(dc):.3f}"
    )
    good = sum(1 for d in dc if d < 0.10)
    okish = sum(1 for d in dc if 0.10 <= d < 0.20)
    poor = sum(1 for d in dc if d >= 0.20)
    print(
        f"  <0.10 faithful: {good}   0.10-0.20 acceptable: {okish}   >=0.20 poor outline: {poor}"
    )

    # Identity summary, is the correct BMP the nearest?
    rank1 = sum(1 for r in results if r["rank"] == 1)
    top3 = sum(1 for r in results if r["rank"] <= 3)
    print("\n=== IDENTITY (is the correct specimen's BMP the NEAREST match?) ===")
    print(
        f"  correct BMP is nearest (rank 1): {rank1}/{len(results)} = {100 * rank1 / len(results):.0f}%"
    )
    print(f"  correct BMP in top-3:            {top3}/{len(results)}")
    print(
        f"  (pool size {results[0]['n_pool']} → chance rank-1 ≈ {100 / results[0]['n_pool']:.0f}%)"
    )

    # per paper
    from collections import defaultdict

    pp = defaultdict(lambda: [0, 0, []])
    for r in results:
        pp[r["paper"]][0] += 1
        if r["rank"] == 1:
            pp[r["paper"]][1] += 1
        pp[r["paper"]][2].append(r["d_correct"])
    print("\nBy paper: identity rank-1 / testable, median fidelity")
    for pap, (n, r1, ds) in sorted(pp.items()):
        print(f"  {pap:24} identity {r1}/{n}   fidelity median {np.median(ds):.3f}")

    # worst offenders
    print("\nWorst identity (correct BMP NOT nearest):")
    for r in sorted(results, key=lambda x: -x["rank"]):
        if r["rank"] == 1:
            continue
        print(
            f"  H{r['human']} (P{r['pipe']}) {r['paper']}: correct-rank={r['rank']} "
            f"d_correct={r['d_correct']:.3f} nearest=H{r['nearest']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
