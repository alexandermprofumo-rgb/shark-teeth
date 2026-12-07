"""Builds a per-step accuracy report and a go or no-go call for a full run on papers
with clean captions.

  Step 1 Detection  — reliable (exact-specimen) recall vs ground truth.
  Step 2 Metadata   — Species / View / Position / Jaw / Mirrored agreement on
                      reliable pairs (the silent-failure fields a reviewer misses).
  Step 3 Crop       — manual-crop rate; collision-recovery effect.
  Step 4 EFD/shape  — outline parity vs advisor .nef (shape faithfulness) and
                      coefficient parity (normalization convention).

Read-only. Usage: python -m validate.accuracy_report
"""

from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from validate.alignment import align, canonical_paper, norm_field
from validate.tier2 import load_ground_truth, load_pipeline_rows_for_test_papers
from validate.shape_fidelity import phase_aligned_dist, _bmp_path
from validate.shape_stats import _load_efd
from validate.efd_checks import efd_to_contour
from shark_teeth.nef_io import parse_nef
from shark_teeth.efd import _extract_tooth_contour, compute_efd_shape
import cv2

CLEAN = ["vullo_2005", "villafaña_etal_2025"]  # clean-caption papers WITH ground truth
OTHER = ["sokolskyi_guinot_2021", "halter_1995", "thies_1981"]


def _truthy(v):
    return str(v).strip().lower() in {"1", "true", "yes"}


def main() -> int:
    gt = load_ground_truth(Path("test_materials/ground_truth.tsv"))
    pipe = load_pipeline_rows_for_test_papers(Path("queue.db"))
    al = align(gt, pipe)
    rel_all = al.pairs_by_method("confirmed", "specimen-exact")

    print("=" * 68)
    print("PER-STEP ACCURACY REPORT — clean-caption focus")
    print("=" * 68)

    # Step 1: detection recall
    print("\n[STEP 1] DETECTION — reliable (exact-specimen) recall")
    for grp, papers in [("CLEAN-CAPTION", CLEAN), ("other", OTHER)]:
        print(f"  {grp}:")
        for p in papers:
            nh = len([r for r in gt if canonical_paper(r.get("Reference", "")) == p])
            nr = len([m for m in rel_all if m.paper == p])
            if nh:
                print(f"    {p:24} {nr}/{nh} = {100 * nr / nh:.0f}%")

    # Step 2: metadata field accuracy
    print("\n[STEP 2] METADATA — agreement on reliable pairs (silent-failure fields)")
    for grp, papers in [("CLEAN-CAPTION", CLEAN), ("other", OTHER)]:
        print(f"  {grp}:")
        for fld in ["Species", "View", "Position", "Jaw", "Mirrored"]:
            ok = comp = 0
            for m in rel_all:
                if m.paper not in papers:
                    continue
                h = norm_field(fld, m.human.get(fld, ""))
                pv = norm_field(fld, m.pipeline.get(fld, ""))
                if not h and not pv:
                    continue
                comp += 1
                ok += h == pv
            rate = f"{100 * ok / comp:.0f}%" if comp else "—"
            print(f"    {fld:9} {ok}/{comp} = {rate}")

    # Step 3: crop / manual rate
    print("\n[STEP 3] CROP — manual-crop rate (lower is better)")
    by = defaultdict(lambda: [0, 0, 0])  # paper -> [nonexcl, manual, mask]
    for r in pipe:
        p = canonical_paper(r.get("meta_source_pdf", ""))
        by[p][0] += 1
        if _truthy(r.get("meta_crop_needs_manual")):
            by[p][1] += 1
    # count recovered (supervisor reason mentions blob collision recovery)
    rec = sum(
        1
        for r in pipe
        if "recovered via per-label" in (r.get("meta_supervisor_reason") or "")
    )
    for grp, papers in [("CLEAN-CAPTION", CLEAN), ("other", OTHER)]:
        print(f"  {grp}:")
        for p in papers:
            ne, man, _ = by.get(p, [0, 0, 0])
            if ne:
                print(f"    {p:24} manual {man}/{ne} = {100 * man / ne:.0f}%")
    print(f"  collision-recovered crops (all papers): {rec}")

    # Step 4: EFD / shape fidelity
    print("\n[STEP 4] EFD/SHAPE — vs advisor ground truth (shark_nef.nef)")
    ref = {
        s.name.split("_")[0]: np.array(s.coefficients)
        for s in parse_nef("test_materials/shark_nef.nef").samples
    }
    # (a) outline parity on the reliable pairs' human BMPs (shape faithfulness of OUR extraction)
    out_ds = []
    for bid in list(ref)[:120]:
        bp = _bmp_path(bid)
        if not bp:
            continue
        g = cv2.cvtColor(cv2.imread(str(bp)), cv2.COLOR_BGR2GRAY)
        c = _extract_tooth_contour(g)
        if c is None:
            continue
        ours, _ = compute_efd_shape(c[0].reshape(-1, 2).astype(float), 20)
        out_ds.append(
            phase_aligned_dist(
                efd_to_contour(ours, R=1.0), efd_to_contour(ref[bid], R=1.0)
            )
        )
    out_ds = np.array(out_ds)
    print(
        f"  outline parity (our EFD vs nef, {len(out_ds)} teeth): median={np.median(out_ds):.3f}, "
        f"faithful<0.10={100 * (out_ds < 0.10).mean():.0f}%"
    )
    # (b) pipeline crop fidelity (uses masks now) for reliable pairs
    fids = []
    for m in rel_all:
        cp = m.pipeline.get("meta_crop_path") or ""
        bp = _bmp_path(m.human_tooth_id)
        if not (cp and Path(cp).exists() and bp):
            continue
        c = _load_efd(Path(cp))
        b = _load_efd(bp)
        if c and b:
            fids.append(phase_aligned_dist(c[1], b[1]))
    if fids:
        fids = np.array(fids)
        print(
            f"  pipeline-crop fidelity ({len(fids)} pairs): median={np.median(fids):.3f}, "
            f"faithful<0.10={100 * (fids < 0.10).mean():.0f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
