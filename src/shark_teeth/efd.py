"""Computes elliptic Fourier descriptors of a tooth outline with the normalization SHAPE
uses, so results compare directly with SHAPE output.

Algorithm
---------
Kuhl & Giardina (1982) EFDs.  Normalization: "based on longest radius" with
rotation invariance, the coordinate frame is rotated so the farthest contour
point lies on the +x axis, then all coefficients are divided by that distance.
DC offset is not included (SHAPE outputs #CONST 0 0 0 0).

Pipeline
--------
    image_to_efd(img)
        → grayscale + Otsu binarize
        → polarity detect (tooth vs background)
        → largest external contour (CHAIN_APPROX_NONE)
        → winding correction + rotate frame so farthest point → +x
        → Kuhl-Giardina EFDs / longest radius
        → NefSample + diagnostics dict
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from shark_teeth.nef_io import NefFile, NefSample, write_nef


# Core EFD math


def compute_efd_raw(contour: np.ndarray, n_harmonics: int) -> np.ndarray:
    """
    Kuhl-Giardina EFDs (no normalization).

    Parameters
    ----------
    contour    : (K, 2) float array of (x, y) contour points in order.
    n_harmonics: number of harmonics N.

    Returns
    -------
    (N, 4) array, columns are a_n, b_n, c_n, d_n for n = 1..N.
    """
    x = np.concatenate([contour[:, 0].astype(float), contour[:1, 0]])
    y = np.concatenate([contour[:, 1].astype(float), contour[:1, 1]])
    dx = np.diff(x)
    dy = np.diff(y)
    dt = np.sqrt(dx**2 + dy**2)
    dt[dt == 0] = 1e-10
    t = np.concatenate([[0.0], np.cumsum(dt)])
    T = t[-1]

    coeffs = np.zeros((n_harmonics, 4), dtype=np.float64)
    harmonic_idx = np.arange(1, n_harmonics + 1)
    factor = T / (2.0 * harmonic_idx**2 * np.pi**2)  # (N,)

    # Vectorised over harmonics
    phase0 = 2.0 * np.pi * harmonic_idx[:, None] * t[:-1][None, :] / T  # (N, K)
    phase1 = 2.0 * np.pi * harmonic_idx[:, None] * t[1:][None, :] / T

    cos_diff = np.cos(phase1) - np.cos(phase0)  # (N, K)
    sin_diff = np.sin(phase1) - np.sin(phase0)

    dx_dt = dx / dt  # (K,)
    dy_dt = dy / dt

    coeffs[:, 0] = factor * (cos_diff * dx_dt).sum(axis=1)  # a_n
    coeffs[:, 1] = factor * (sin_diff * dx_dt).sum(axis=1)  # b_n
    coeffs[:, 2] = factor * (cos_diff * dy_dt).sum(axis=1)  # c_n
    coeffs[:, 3] = factor * (sin_diff * dy_dt).sum(axis=1)  # d_n
    return coeffs


def _signed_area(c: np.ndarray) -> float:
    """Shoelace signed area. Positive = CW in image coords (y-down)."""
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def longest_radius_start(
    contour: np.ndarray,
    cx: float | None = None,
    cy: float | None = None,
) -> tuple[np.ndarray, float, int]:
    """
    Reorder contour so the point farthest from (cx, cy) is first.

    If cx/cy are not provided, uses the outline centroid (mean of contour points).

    Returns
    -------
    reordered contour, longest_radius R, original start index
    """
    if cx is None:
        cx = float(contour[:, 0].mean())
    if cy is None:
        cy = float(contour[:, 1].mean())
    dist2 = (contour[:, 0] - cx) ** 2 + (contour[:, 1] - cy) ** 2
    start = int(dist2.argmax())
    R = float(np.sqrt(dist2[start]))
    return np.roll(contour, -start, axis=0), R, start


def first_harmonic_normalize(coeffs: np.ndarray) -> np.ndarray:
    """
    SHAPE / Kuhl-Giardina first-harmonic normalization of raw EFD coefficients.

    Makes coefficients invariant to size, rotation, and contour starting point by
    standardizing on the first harmonic ellipse (canonical form: a1=1, b1=0, c1=0,
    d1=aspect). This is the normalization SHAPE's CHC2NEF uses, so coefficients are
    directly comparable to human-digitized .nef files, unlike our longest-radius
    normalization, which yields the same SHAPE but different coefficients.

    NOTE: the advisor reference (shark_nef.nef) is NOT in canonical form (b1,c1≠0),
    i.e. it was exported without full first-harmonic normalization. To achieve
    coefficient parity, either (a) export SHAPE NEFs with first-harmonic
    normalization ON, or (b) match the reference's exact convention. Outline parity
    is already ~0.044 (validate/nef_parity.py), so the shape is faithful regardless.

    Parameters
    ----------
    coeffs : (N,4) raw Kuhl-Giardina coefficients (a_n,b_n,c_n,d_n).

    Returns
    -------
    (N,4) normalized coefficients.
    """
    coeffs = coeffs.astype(float).copy()
    N = len(coeffs)

    def _apply(tau: float) -> np.ndarray:
        # Phase shift by tau, then rotate the 1st-harmonic major axis onto +x,
        # then scale so a1 = 1.
        ph = np.zeros_like(coeffs)
        for n in range(1, N + 1):
            ct, st = np.cos(n * tau), np.sin(n * tau)
            a, b, c, d = coeffs[n - 1]
            ph[n - 1] = [
                a * ct + b * st,
                -a * st + b * ct,
                c * ct + d * st,
                -c * st + d * ct,
            ]
        a1, b1, c1, d1 = ph[0]
        psi = np.arctan2(c1, a1)
        cp, sp = np.cos(psi), np.sin(psi)
        out = np.zeros_like(ph)
        for n in range(N):
            a, b, c, d = ph[n]
            out[n] = [
                cp * a + sp * c,
                cp * b + sp * d,
                -sp * a + cp * c,
                -sp * b + cp * d,
            ]
        E = out[0, 0]
        if abs(E) > 1e-12:
            out /= E
        return out

    a1, b1, c1, d1 = coeffs[0]
    # Phase shift tau aligns the contour starting point with a 1st-harmonic axis.
    # arctan2 fixes tau only up to +pi/2 (the half-angle branch), which swaps the
    # major and minor axes and flips the sign of every higher harmonic, so the
    # canonical form was NOT invariant to the contour starting point (a roll of the
    # same outline produced a different, sign-flipped normalization). Resolve the
    # branch deterministically: try tau and tau+pi/2 and keep the one that puts the
    # SEMI-MAJOR axis on +x (|a1| >= |d1|, i.e. aspect <= 1). This makes the
    # normalization stable under start-point rolls while preserving genuine
    # reflection/mirror differences (a tooth and its mirror stay distinct).
    denom = a1**2 + c1**2 - b1**2 - d1**2
    tau = 0.5 * np.arctan2(2.0 * (a1 * b1 + c1 * d1), denom)
    tau_best = tau
    out = _apply(tau_best)
    if abs(out[0, 3]) > 1.0 + 1e-9:  # minor axis longer than major -> wrong branch
        tau_best = tau + np.pi / 2.0
        out = _apply(tau_best)
    # Remaining freedom: tau_best vs tau_best+pi is a 180-degree start-point shift,
    # the SAME shape, but it flips the sign of the higher-harmonic terms. Pin it
    # canonically by requiring the lowest-order asymmetry term (b2) to be >= 0.
    if N >= 2:
        alt = _apply(tau_best + np.pi)
        if alt[1, 1] > out[1, 1]:
            out = alt
    return out


def compute_efd_shape(
    contour: np.ndarray,
    n_harmonics: int = 20,
    normalization: str = "longest_radius",
) -> tuple[np.ndarray, float]:
    """
    SHAPE-compatible EFDs with rotation-invariant "longest radius" normalization.

    Steps
    -----
    1. Winding: enforce positive signed area (CW in image coords) by reversing
       the contour if signed_area < 0.
    2. Center on outline centroid (mean of contour points).
    3. Rotate the coordinate frame by -θ so the farthest point lies on +x.
    4. Roll the contour to start at that farthest point.
    5. Compute Kuhl-Giardina EFDs and divide by R (the farthest distance).

    This makes the output invariant to translation, scale, and rotation, so
    a crown-up and a crown-right BMP of the same tooth produce identical
    coefficients.

    Parameters
    ----------
    contour    : (K, 2) array of (x, y) contour points (OpenCV convention,
                 y-axis pointing down).
    n_harmonics: number of harmonics.

    Returns
    -------
    coefficients (N, 4), longest_radius R (in the original pixel units)
    """
    c = contour.astype(float)
    if _signed_area(c) < 0:
        c = c[::-1]

    if normalization == "first_harmonic":
        # SHAPE / CHC2NEF convention: normalize on the first-harmonic ellipse.
        # Coefficients are directly comparable to human .nef files.
        raw = compute_efd_raw(c, n_harmonics)
        R = float(np.hypot(*(c - c.mean(0)).T).max())
        return first_harmonic_normalize(raw), R

    # Default: "longest_radius", rotation-invariant, farthest point -> +x.
    c = c - c.mean(0)  # center on outline centroid
    norms = np.hypot(c[:, 0], c[:, 1])
    far_idx = int(norms.argmax())
    far = c[far_idx]
    R = float(norms[far_idx])
    theta = np.arctan2(far[1], far[0])
    cos_t, sin_t = np.cos(-theta), np.sin(-theta)
    Rmat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    c_rot = c @ Rmat.T  # farthest point now on +x
    c_rot = np.roll(c_rot, -far_idx, axis=0)  # start at farthest point
    coeffs = compute_efd_raw(c_rot, n_harmonics)
    if R > 0:
        coeffs /= R
    return coeffs, R


# Contour extraction


def _extract_tooth_contour(
    gray: np.ndarray,
) -> tuple[np.ndarray, float, float] | None:
    """
    Otsu-binarize and return (contour, area_cx, area_cy) for the tooth.

    Polarity: chooses the binary region whose largest connected component
    does NOT span the full image (that region is the tooth, not background).
    Fills enclosed holes before tracing so CHAIN_APPROX_NONE gives a clean
    external outline.

    Returns
    -------
    (contour (K,2) xy, area_cx, area_cy) or None if extraction fails.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape

    def _largest_nonbg_contour(
        mask: np.ndarray,
    ) -> tuple[np.ndarray, float, float] | None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx == 0 and by == 0 and bw == w and bh == h:
            return None
        # Fill the contour to get a solid mask -> area centroid via moments
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c], -1, 255, -1)
        M = cv2.moments(filled)
        if M["m00"] == 0:
            return None
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        # Re-trace the filled mask's external contour for a hole-free outline
        cnts2, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts2:
            return None
        return cnts2[0].reshape(-1, 2), cx, cy

    def _extract(mask: np.ndarray) -> tuple[np.ndarray, float, float] | None:
        r = _largest_nonbg_contour(mask)
        if r is None:
            r = _largest_nonbg_contour(255 - mask)
        return r

    def _solidity(cont: np.ndarray) -> float:
        c32 = cont.astype(np.float32).reshape(-1, 1, 2)
        hull = float(cv2.contourArea(cv2.convexHull(c32)))
        return (float(cv2.contourArea(c32)) / hull) if hull > 0 else 0.0

    # First pass: raw Otsu. Clean, well-contrasted teeth extract correctly here and
    # are left untouched (morphological ops would round their cusps and add error).
    result = _extract(binary)

    # Repair pass, ONLY when the first pass looks fragmented (specular glare /
    # translucent enamel splitting the tooth into pieces, giving a ragged low-
    # solidity outline or no contour at all). Close small gaps and re-extract, and
    # keep the repaired outline only if it is actually more solid. This confines the
    # morphology to the failure cases instead of degrading the clean majority.
    if result is None or _solidity(result[0]) < 0.6:
        _k = max(3, min(h, w) // 100)
        _kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k, _k))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _kernel)
        repaired = _extract(closed)
        if repaired is not None and (
            result is None or _solidity(repaired[0]) > _solidity(result[0])
        ):
            result = repaired

    return result


# Comparison harness


def compare_coefficients(
    ours: np.ndarray,
    reference: np.ndarray,
    tol: float = 1e-4,
) -> dict:
    """
    Per-harmonic comparison between our EFDs and a reference (NEF) sample.

    Returns a dict with per-harmonic max absolute error, overall pass/fail,
    and the worst harmonic.
    """
    n = min(len(ours), len(reference))
    diff = np.abs(ours[:n] - reference[:n])
    per_harmonic_max = diff.max(axis=1)  # (N,)
    worst_n = int(per_harmonic_max.argmax()) + 1
    worst_err = float(per_harmonic_max.max())
    passed = bool(worst_err <= tol)
    return {
        "passed": passed,
        "tolerance": tol,
        "worst_harmonic": worst_n,
        "worst_error": worst_err,
        "per_harmonic_max_err": per_harmonic_max.tolist(),
        "mean_abs_err": float(diff.mean()),
        "n_harmonics_compared": n,
    }


def print_comparison_report(
    name: str,
    report: dict,
    ref_coeffs: np.ndarray | None = None,
    our_coeffs: np.ndarray | None = None,
) -> None:
    status = "PASS" if report["passed"] else "FAIL"
    print(f"\n[{status}] {name}  tol={report['tolerance']:.1e}")
    print(
        f"  worst harmonic : n={report['worst_harmonic']}  "
        f"max_err={report['worst_error']:.4e}"
    )
    print(f"  mean abs err   : {report['mean_abs_err']:.4e}")
    if not report["passed"] and ref_coeffs is not None and our_coeffs is not None:
        n = report["worst_harmonic"] - 1
        print(f"  harmonic {n + 1:2d} ref : {ref_coeffs[n]}")
        print(f"  harmonic {n + 1:2d} ours: {our_coeffs[n]}")


# Full pipeline


def image_to_efd(
    img: np.ndarray,
    n_harmonics: int = 20,
    sample_name: str = "1_1",
) -> dict:
    """
    Full pipeline: image array -> SHAPE-compatible NefSample + diagnostics.

    Normalization: "based on longest radius" with rotation invariance.
      - Winding is enforced (CW in image coords).
      - Coordinate frame is rotated so the farthest contour point -> +x axis.
      - All coefficients divided by R (the farthest distance in pixels).
      - Output is invariant to image orientation (crown-up = crown-right).

    Parameters
    ----------
    img          : uint8 array (HxW grayscale or HxWx3 RGB).
    n_harmonics  : number of EFD harmonics (SHAPE default = 20).
    sample_name  : name written to the NefSample (e.g. "34_1").

    Returns
    -------
    dict with keys:
        "sample"        : NefSample or None (if extraction failed)
        "success"       : bool
        "needs_manual"  : bool (True if contour has discontinuities > 1.5 px)
        "n_points"      : int
        "longest_radius": float  (R in pixels)
        "area_centroid" : (cx, cy) in pixels
        "notes"         : str
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    extraction = _extract_tooth_contour(gray)
    if extraction is None:
        return {
            "sample": None,
            "success": False,
            "needs_manual": True,
            "n_points": 0,
            "longest_radius": 0.0,
            "area_centroid": None,
            "notes": "contour extraction failed",
        }

    contour, cx, cy = extraction

    # Gappy contour check: CHAIN_APPROX_NONE gives every pixel; jumps > 1.5 px
    # indicate a disconnected or fragmented contour.
    diffs = np.diff(contour, axis=0)
    gaps = np.sqrt((diffs**2).sum(axis=1))
    has_gaps = bool((gaps > 1.5).any())

    # Solidity gate: a faithful tooth outline is fairly convex (area ≈ its convex
    # hull). A ragged/fragmented contour from a failed glare/translucent
    # segmentation has a much lower area/hull ratio. Clean teeth here sit ≥0.77;
    # gross failures drop below ~0.5. Route low-solidity extractions to review
    # instead of emitting a corrupt outline that would silently poison the EFD.
    _c32 = contour.astype(np.float32).reshape(-1, 1, 2)
    _area = float(cv2.contourArea(_c32))
    _hull = float(cv2.contourArea(cv2.convexHull(_c32)))
    solidity = (_area / _hull) if _hull > 0 else 0.0
    low_solidity = solidity < 0.5

    needs_manual = has_gaps or low_solidity
    if low_solidity and has_gaps:
        note = f"gappy + ragged contour (solidity {solidity:.2f}) — flag for review"
    elif low_solidity:
        note = f"ragged contour (solidity {solidity:.2f}) — likely glare/translucent segmentation failure"
    elif has_gaps:
        note = "gappy contour — flag for review"
    else:
        note = ""

    coeffs, R = compute_efd_shape(contour, n_harmonics)
    sample = NefSample(name=sample_name, coefficients=coeffs)

    return {
        "sample": sample,
        "success": True,
        "needs_manual": needs_manual,
        "n_points": len(contour),
        "longest_radius": R,
        "area_centroid": (cx, cy),
        "solidity": solidity,
        "notes": note,
    }


# Batch processing


def process_bmp_to_nef(
    bmp_paths: list[Path | str],
    output_nef: Path | str,
    n_harmonics: int = 20,
    sample_names: list[str] | None = None,
) -> list[dict]:
    """
    Process a list of BMP files and write one .nef with all samples.

    Returns list of per-file result dicts from image_to_efd.
    """
    results = []
    samples = []
    for i, p in enumerate(bmp_paths):
        p = Path(p)
        # Prefer the pipeline's saved clean binary mask over re-thresholding the
        # lossy image: the mask is the pipeline's actual segmentation, so it avoids
        # re-introducing the glare/translucency Otsu failure at the EFD stage. Both
        # "{id}_mask.png" (sibling of a "{id}_crop.jpg") and "{stem}_mask.png" are
        # accepted; falls back to the image itself when no mask is present.
        _mask = None
        for _cand in (
            p.with_name(p.name.replace("_crop.jpg", "_mask.png")),
            p.with_name(p.stem + "_mask.png"),
        ):
            if _cand != p and _cand.exists():
                _mask = _cand
                break
        src = _mask if _mask is not None else p
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            results.append(
                {
                    "file": str(p),
                    "success": False,
                    "needs_manual": True,
                    "notes": "could not read file",
                }
            )
            continue
        name = sample_names[i] if sample_names else f"{i + 1}_1"
        res = image_to_efd(img, n_harmonics=n_harmonics, sample_name=name)
        res["file"] = str(p)
        results.append(res)
        if res["success"]:
            samples.append(res["sample"])

    nef = NefFile(n_harmonics=n_harmonics, samples=samples)
    write_nef(nef, output_nef)
    return results
