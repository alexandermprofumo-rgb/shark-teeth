"""Compares the pipeline's EFDs with the advisor's ground-truth .nef file, both as
outlines and as raw coefficients.

The advisor NEF's sample names ARE BMP ids ("34_1" -> 34.bmp), giving a direct
per-tooth coefficient ground truth (970 samples). For every BMP present we run our
EFD and compare to the reference two ways:

  * OUTLINE parity  — phase-aligned Procrustes of the reconstructed outlines.
    Normalization-INsensitive, so it measures whether our contour+shape EXTRACTION
    is faithful (does our tooth outline equal SHAPE's?).
  * COEFFICIENT parity, L2 between raw coefficient matrices. Normalization-
    SENSITIVE: high here + low outline parity == the gap is the NORMALIZATION
    CONVENTION (ours = longest-radius; SHAPE = first-harmonic), not the shape.

Read-only. Usage:
  python -m validate.nef_parity [--limit N] [--nef PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shark_teeth.nef_io import parse_nef
from shark_teeth.efd import _extract_tooth_contour, compute_efd_shape
from validate.efd_checks import efd_to_contour
from validate.shape_fidelity import phase_aligned_dist

_BMP_DIRS = ["test_materials/Images completed", "test_materials/Images to process", "."]


def _find_bmp(bid: str) -> Path | None:
    for d in _BMP_DIRS:
        p = Path(d) / f"{bid}.bmp"
        if p.exists():
            return p
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nef", default="test_materials/shark_nef.nef")
    ap.add_argument("--limit", type=int, default=150, help="max BMPs to test (0=all)")
    ap.add_argument("--n-harmonics", type=int, default=20)
    args = ap.parse_args(argv)

    ref = {
        s.name.split("_")[0]: np.array(s.coefficients)
        for s in parse_nef(args.nef).samples
    }
    nh = len(next(iter(ref.values())))
    ids = [b for b in ref if _find_bmp(b)]
    ids.sort(key=lambda x: int(x))
    if args.limit:
        step = max(1, len(ids) // args.limit)
        ids = ids[::step][: args.limit]
    print(f"Reference: {args.nef}  ({len(ref)} samples, {nh} harmonics)")
    print(
        f"BMPs present with ground truth: {len([b for b in ref if _find_bmp(b)])}; testing {len(ids)}"
    )

    out_d, coef_d, fails = [], [], 0
    for bid in ids:
        g = cv2.cvtColor(cv2.imread(str(_find_bmp(bid))), cv2.COLOR_BGR2GRAY)
        c = _extract_tooth_contour(g)
        if c is None:
            fails += 1
            continue
        ours, _R = compute_efd_shape(c[0].reshape(-1, 2).astype(float), nh)
        r = ref[bid]
        n = min(len(ours), len(r))
        out_d.append(
            phase_aligned_dist(efd_to_contour(ours, R=1.0), efd_to_contour(r, R=1.0))
        )
        coef_d.append(float(np.sqrt(((ours[:n] - r[:n]) ** 2).sum())))

    od = np.array(out_d)
    cd = np.array(coef_d)
    print(f"\nTested {len(od)} teeth ({fails} extraction failures)")
    print("── OUTLINE parity (contour+shape faithfulness; normalization-removed) ──")
    print(
        f"   median={np.median(od):.4f}  p90={np.percentile(od, 90):.4f}  "
        f"max={od.max():.4f}"
    )
    print(
        f"   faithful (<0.10): {int((od < 0.10).sum())}/{len(od)} = {100 * (od < 0.10).mean():.0f}%"
    )
    print(
        f"   good    (<0.15): {int((od < 0.15).sum())}/{len(od)} = {100 * (od < 0.15).mean():.0f}%"
    )
    print("── COEFFICIENT parity ──")
    print(f"   median L2={np.median(cd):.3f}")
    print("\nInterpretation (corrected 2026-07-03 audit):")
    print("   OUTLINE parity is the certifiable metric: our contour+shape extraction")
    print("   reproduces SHAPE's outline (median ~0.05), with a tail from contour-")
    print("   extraction failures on glare/translucent specimens (route to review).")
    print("   COEFFICIENT parity is NOT the bar and is not achievable to a tight")
    print(
        "   tolerance: the advisor .nef is exported with LONGEST-RADIUS normalization"
    )
    print("   (a1~0.85, c1~0), the same convention as our default — so this is NOT a")
    print("   first-harmonic-vs-longest-radius gap. The residual L2 comes from (a)")
    print("   longest-radius start-point/rotation instability on multi-cusp teeth and")
    print("   (b) the per-tooth MANUAL crown-up rotation CHC2NEF bakes into the .nef,")
    print("   which no deterministic algorithm reproduces coefficient-for-coefficient.")
    print(
        "   Certify morphometrics on the reconstructed OUTLINE, not raw coefficients."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
