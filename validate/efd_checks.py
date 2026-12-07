"""EFD checks used by Tier 1 and Tier 2, covering extraction, round-trip fidelity,
winding and parity with SHAPE.

Four checks per tooth:
  1. Extraction success + area plausibility
  2. Roundtrip IoU and Hausdorff distance (encoding fidelity)
  3. Orientation/winding invariant (h1 determinant sign)
  4. NEF parity (pipeline EFD vs human SHAPE EFD for a matched BMP)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import directed_hausdorff

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from shark_teeth.efd import (
    _extract_tooth_contour,
    _signed_area,
    compute_efd_shape,
)
from shark_teeth.nef_io import NefSample, parse_nef

# What compute_efd_shape raises on an empty or degenerate contour
EFD_ERRORS = (ValueError, IndexError, ZeroDivisionError)


# Tuneable thresholds

MIN_AREA_FRAC = 0.005  # tooth should cover ≥ 0.5% of crop area
MAX_AREA_FRAC = 0.97  # tooth should not flood the whole image
MIN_CONTOUR_POINTS = 20  # degenerate if fewer than this
MIN_ROUNDTRIP_IOU = 0.80  # encoding must round-trip at ≥ 80% IoU
MAX_HAUSDORFF_FRAC = 0.15  # Hausdorff ≤ 15% of longest radius
NEF_PARITY_TOL = 1e-3  # max L∞ per-coefficient diff (SHAPE uses 7 decimal places)


# Reconstruction helper


def efd_to_contour(
    coeffs: np.ndarray,
    R: float = 1.0,
    n_points: int = 500,
) -> np.ndarray:
    """Reconstruct (x, y) contour from EFD coefficients (centroid-centred, rotated frame).

    coeffs: (N, 4), normalized coefficients from compute_efd_shape
    R:      longest radius in pixels; multiply to get pixel-scale contour
    """
    t = np.linspace(0, 1, n_points, endpoint=False)
    x = np.zeros(n_points)
    y = np.zeros(n_points)
    for n_idx, (a, b, c, d) in enumerate(coeffs, 1):
        phase = 2.0 * np.pi * n_idx * t
        x += R * (a * np.cos(phase) + b * np.sin(phase))
        y += R * (c * np.cos(phase) + d * np.sin(phase))
    return np.column_stack([x, y])


def _contour_to_rotated_frame(
    contour: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply the same pre-processing as compute_efd_shape and return (c_rot, R)."""
    c = contour.astype(float)
    if _signed_area(c) < 0:
        c = c[::-1]
    c = c - c.mean(0)
    norms = np.hypot(c[:, 0], c[:, 1])
    far_idx = int(norms.argmax())
    R = float(norms[far_idx])
    if R < 1e-6:
        return c, R
    far = c[far_idx]
    theta = np.arctan2(far[1], far[0])
    cos_t, sin_t = np.cos(-theta), np.sin(-theta)
    Rmat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    c_rot = c @ Rmat.T
    c_rot = np.roll(c_rot, -far_idx, axis=0)
    return c_rot, R


def _rasterize_contour(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Fill a closed contour onto a uint8 mask of given (H, W) shape."""
    mask = np.zeros(shape, dtype=np.uint8)
    poly = pts.astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [poly], 255)
    return mask


def _iou_masks(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(((m1 > 0) & (m2 > 0)).sum())
    union = int(((m1 > 0) | (m2 > 0)).sum())
    return inter / union if union > 0 else 0.0


# Per-tooth EFD gate


@dataclass
class EfdGateResult:
    tooth_id: str
    crop_path: str
    pass_gate: bool
    failure_reason: str = ""
    # Check 1
    extraction_ok: bool = False
    area_frac: float = 0.0
    n_contour_points: int = 0
    # Check 2
    roundtrip_iou: float = 0.0
    hausdorff_px: float = 0.0
    hausdorff_frac: float = 0.0  # hausdorff / longest_radius
    # Check 3
    det_h1: float = 0.0
    winding_ok: bool = False
    # Check 4 (only set when a NEF sample is provided)
    nef_parity_max_diff: float = float("nan")
    nef_parity_ok: bool | None = None
    notes: list[str] = field(default_factory=list)


def run_efd_gate(
    crop_path: str | Path,
    tooth_id: str = "",
    n_harmonics: int = 20,
    nef_sample: NefSample | None = None,
) -> EfdGateResult:
    """
    Run all four EFD checks on one crop image.

    nef_sample: if provided, compare our normalized coefficients to the SHAPE NEF
                coefficients (check 4).
    """
    crop_path = str(crop_path)
    result = EfdGateResult(tooth_id=tooth_id, crop_path=crop_path, pass_gate=False)

    img = cv2.imread(crop_path)
    if img is None:
        result.failure_reason = "cannot_load_image"
        return result

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    # Check 1: Extraction success + area plausibility
    extracted = _extract_tooth_contour(gray)
    if extracted is None:
        result.failure_reason = "contour_extraction_failed"
        return result

    contour, cx, cy = extracted
    # contour shape from OpenCV: (K, 1, 2) -> reshape to (K, 2)
    contour_2d = contour.reshape(-1, 2).astype(float)

    result.extraction_ok = True
    result.n_contour_points = len(contour_2d)
    if result.n_contour_points < MIN_CONTOUR_POINTS:
        result.failure_reason = f"too_few_contour_points({result.n_contour_points})"
        return result

    # Area from shoelace
    x_c, y_c = contour_2d[:, 0], contour_2d[:, 1]
    area = 0.5 * abs(float(np.sum(x_c * np.roll(y_c, -1) - np.roll(x_c, -1) * y_c)))
    result.area_frac = area / (h_img * w_img) if h_img * w_img > 0 else 0.0
    if result.area_frac < MIN_AREA_FRAC:
        result.failure_reason = f"area_too_small({result.area_frac:.4f})"
        return result
    if result.area_frac > MAX_AREA_FRAC:
        result.failure_reason = f"area_too_large({result.area_frac:.4f})"
        return result

    try:
        coeffs, R = compute_efd_shape(contour_2d, n_harmonics)
    except Exception as exc:
        result.failure_reason = f"efd_compute_error({exc})"
        return result

    if R < 1.0:
        result.failure_reason = f"longest_radius_too_small({R:.2f})"
        return result

    # Check 2: Roundtrip IoU and Hausdorff
    c_rot, _ = _contour_to_rotated_frame(contour_2d)
    c_rec = efd_to_contour(coeffs, R)

    # Shift both to positive pixel space for rasterization
    all_pts = np.vstack([c_rot, c_rec])
    mn = all_pts.min(0) - 1
    c_rot_px = (c_rot - mn).astype(np.int32)
    c_rec_px = (c_rec - mn).astype(np.int32)
    canvas_h = int(all_pts[:, 1].max() - mn[1]) + 2
    canvas_w = int(all_pts[:, 0].max() - mn[0]) + 2

    m_orig = _rasterize_contour(c_rot_px, (canvas_h, canvas_w))
    m_rec = _rasterize_contour(c_rec_px, (canvas_h, canvas_w))
    result.roundtrip_iou = _iou_masks(m_orig, m_rec)

    hd = max(
        directed_hausdorff(c_rot, c_rec)[0],
        directed_hausdorff(c_rec, c_rot)[0],
    )
    result.hausdorff_px = float(hd)
    result.hausdorff_frac = float(hd / R) if R > 0 else 0.0

    if result.roundtrip_iou < MIN_ROUNDTRIP_IOU:
        result.failure_reason = f"roundtrip_iou_low({result.roundtrip_iou:.3f})"
        return result
    if result.hausdorff_frac > MAX_HAUSDORFF_FRAC:
        result.failure_reason = f"hausdorff_high({result.hausdorff_frac:.3f})"
        return result

    # Check 3: Orientation / winding invariant
    # After compute_efd_shape the winding is forced CW (positive signed area).
    # The farthest point is at +x. For a well-formed tooth:
    # det(h1) = a1*d1 - b1*c1 > 0 (SHAPE convention, verified against corpus).
    # Small negative values (> -1e-3) can occur from floating-point noise on
    # symmetric or nearly-circular teeth and are treated as borderline-pass.
    _WINDING_TOL = -1e-3
    a1, b1, c1, d1 = coeffs[0]
    result.det_h1 = float(a1 * d1 - b1 * c1)
    result.winding_ok = result.det_h1 > _WINDING_TOL
    if not result.winding_ok:
        result.failure_reason = f"winding_violation(det_h1={result.det_h1:.4f})"
        result.notes.append(f"det(h1)={result.det_h1:.6f} — expected > 0")
        return result

    # Check 4: NEF parity (optional)
    if nef_sample is not None:
        ref = nef_sample.coefficients
        # Both should be (N, 4) normalized
        if ref.shape != coeffs.shape:
            result.notes.append(
                f"NEF parity skipped: shape mismatch ours={coeffs.shape} ref={ref.shape}"
            )
        else:
            max_diff = float(np.abs(coeffs - ref).max())
            result.nef_parity_max_diff = max_diff
            result.nef_parity_ok = max_diff <= NEF_PARITY_TOL
            if not result.nef_parity_ok:
                result.notes.append(
                    f"NEF parity FAIL: max coeff diff={max_diff:.2e} > tol={NEF_PARITY_TOL:.2e}"
                )

    result.pass_gate = True
    return result


# NEF mapping helper


def _procrustes_dist_normalized(A_raw: np.ndarray, B_raw: np.ndarray) -> float:
    """Procrustes distance between two (N,2) contours (both normalized to unit size)."""

    def _prep(P: np.ndarray) -> np.ndarray:
        P = P - P.mean(0)
        norm = np.sqrt((P**2).sum())
        return P / norm if norm > 1e-10 else P

    A = _prep(A_raw)
    B = _prep(B_raw)
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R_opt = Vt.T @ U.T
    A_rot = A @ R_opt
    return float(np.sqrt(((A_rot - B) ** 2).sum()))


def infer_nef_bmp_mapping(
    nef_path: Path,
    bmp_dir: Path,
    candidate_ids: list[int] | None = None,
    max_procrustes: float = 0.10,
) -> dict[int, int] | None:
    """
    Attempt to determine which BMP IDs a NEF file was computed from.

    Strategy:
    1. If len(nef.samples) exactly matches len(candidate_ids), assume sorted order
       then VERIFY with Procrustes distance. If any sample exceeds max_procrustes,
       the sorted hypothesis is rejected and we return None.
    2. Otherwise: greedy nearest-neighbour by Procrustes distance. Any sample with
       best distance > max_procrustes causes the whole mapping to fail (return None).

    Returns {nef_sample_index (1-based): bmp_id} or None if matching fails.
    """
    nef = parse_nef(nef_path)
    n_samples = len(nef.samples)

    # Pre-compute NEF reconstructed outlines (N=500 points, normalized)
    nef_recs: dict[int, np.ndarray] = {}
    for sample in nef.samples:
        k = int(sample.name.split("_")[0])
        rec = efd_to_contour(sample.coefficients, R=1.0)
        nef_recs[k] = rec

    if candidate_ids is not None:
        bmp_ids = sorted(candidate_ids)
    else:
        bmp_ids = sorted(int(f.stem) for f in bmp_dir.glob("*.bmp"))

    # Pre-compute BMP reconstructed outlines
    bmp_recs: dict[int, np.ndarray] = {}
    for bid in bmp_ids:
        bmp_path = bmp_dir / f"{bid}.bmp"
        if not bmp_path.exists():
            continue
        img = cv2.imread(str(bmp_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        extracted = _extract_tooth_contour(img)
        if extracted is None:
            continue
        contour_2d = extracted[0].reshape(-1, 2).astype(float)
        try:
            coeffs, _ = compute_efd_shape(contour_2d, nef.n_harmonics)
            bmp_recs[bid] = efd_to_contour(coeffs, R=1.0)
        except EFD_ERRORS:
            pass

    def _dist(nef_k: int, bid: int) -> float:
        if bid not in bmp_recs:
            return float("inf")
        return _procrustes_dist_normalized(nef_recs[nef_k], bmp_recs[bid])

    # Case 1: exact count -> try sorted order and verify
    if candidate_ids is not None and len(bmp_ids) == n_samples:
        mapping: dict[int, int] = {}
        sorted_pairs = list(zip(sorted(nef_recs.keys()), bmp_ids, strict=False))
        for k, bid in sorted_pairs:
            d = _dist(k, bid)
            if d > max_procrustes:
                return None  # sorted hypothesis rejected
            mapping[k] = bid
        return mapping

    if len(bmp_ids) < n_samples:
        return None

    # Case 2: greedy Procrustes nearest-neighbour
    mapping = {}
    used: set[int] = set()
    for k in sorted(nef_recs.keys()):
        best_bid, best_dist = -1, float("inf")
        for bid, rec in bmp_recs.items():
            if bid in used:
                continue
            d = _procrustes_dist_normalized(nef_recs[k], rec)
            if d < best_dist:
                best_dist, best_bid = d, bid
        if best_bid < 0 or best_dist > max_procrustes:
            return None  # no confident match
        mapping[k] = best_bid
        used.add(best_bid)

    return mapping
