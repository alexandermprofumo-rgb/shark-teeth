"""Shape statistics for Tier 2, comparing reconstructed outlines of matched human and
pipeline teeth.

For each matched (human, pipeline) pair:
  1. Load both images, extract contour, compute EFD, reconstruct outline.
  2. Procrustes distance between reconstructed outlines.

Aggregate:
  - Median / IQR of Procrustes distances
  - ICC(2,1) on PC scores derived from EFD coefficient vectors
  - PCA downstream-invariance test (species/position clustering preserved)
  - Side-by-side overlay images saved for visual spot-check
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from shark_teeth.efd import (
    _extract_tooth_contour,
    compute_efd_shape,
)
from validate.efd_checks import EFD_ERRORS, efd_to_contour, _procrustes_dist_normalized
from validate.alignment import MatchedPair


# Per-pair result


@dataclass
class PairShapeResult:
    human_tooth_id: str
    pipeline_tooth_id: str
    paper: str
    procrustes_dist: float = float("nan")
    load_ok: bool = False
    failure_reason: str = ""
    human_n_points: int = 0
    pipeline_n_points: int = 0


@dataclass
class ShapeStats:
    n_pairs: int = 0
    n_compared: int = 0
    n_load_fail: int = 0
    procrustes_median: float = float("nan")
    procrustes_iqr: float = float("nan")
    procrustes_p90: float = float("nan")
    icc_value: float = float("nan")
    icc_ci_low: float = float("nan")
    icc_ci_high: float = float("nan")
    icc_n_pairs: int = 0
    pca_overlap_score: float = float(
        "nan"
    )  # Bhattacharyya coeff on PC1/PC2 distributions
    pair_results: list[PairShapeResult] = field(default_factory=list)
    overlay_paths: list[str] = field(default_factory=list)  # saved overlay images


# EFD pipeline for one image


def _load_efd(
    img_path: Path, n_harmonics: int = 20
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load image, extract contour, compute EFD.
    Returns (coeffs (N,4), reconstructed_outline (500,2)) or None on failure.
    """
    # Prefer the pipeline's saved binary mask (clean segmentation) over
    # re-thresholding the lossy color JPEG, when a sibling _mask.png exists.
    p = Path(img_path)
    mask_sibling = p.with_name(p.name.replace("_crop.jpg", "_mask.png"))
    if p.name.endswith("_crop.jpg") and mask_sibling.exists():
        img_path = mask_sibling
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    extracted = _extract_tooth_contour(gray)
    if extracted is None:
        return None
    contour_2d = extracted[0].reshape(-1, 2).astype(float)
    if len(contour_2d) < 20:
        return None
    try:
        coeffs, R = compute_efd_shape(contour_2d, n_harmonics)
    except EFD_ERRORS:
        return None
    if R < 1.0:
        return None
    outline = efd_to_contour(coeffs, R=1.0)  # normalized outline
    return coeffs, outline


# Overlay image


def _save_overlay(
    human_path: Path,
    pipeline_path: Path,
    out_path: Path,
    human_id: str,
    pipeline_id: str,
    procrustes_dist: float,
) -> None:
    """Side-by-side overlay: each image with its reconstructed outline drawn on top."""

    def _draw_outline(
        img_bgr: np.ndarray, coeffs: np.ndarray, R: float, color
    ) -> np.ndarray:
        out = img_bgr.copy()
        h, w = out.shape[:2]
        cx, cy = w / 2, h / 2
        pts = efd_to_contour(coeffs, R=R)
        pts[:, 0] += cx
        pts[:, 1] += cy
        pts_int = pts.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts_int], isClosed=True, color=color, thickness=2)
        return out

    def _load_and_draw(img_path: Path, color) -> np.ndarray | None:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        extracted = _extract_tooth_contour(gray)
        if extracted is None:
            return img
        contour_2d = extracted[0].reshape(-1, 2).astype(float)
        try:
            coeffs, R = compute_efd_shape(contour_2d, 20)
        except EFD_ERRORS:
            return img
        return _draw_outline(img, coeffs, R, color)

    h_img = _load_and_draw(human_path, (0, 255, 0))  # green
    p_img = _load_and_draw(pipeline_path, (0, 100, 255))  # orange

    if h_img is None or p_img is None:
        return

    # Resize to same height
    target_h = 300

    def _resize(img):
        h, w = img.shape[:2]
        scale = target_h / h
        return cv2.resize(img, (int(w * scale), target_h))

    h_img = _resize(h_img)
    p_img = _resize(p_img)

    def _label(img, text):
        out = img.copy()
        cv2.putText(
            out, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
        return out

    h_img = _label(h_img, f"Human {human_id}")
    p_img = _label(p_img, f"Pipeline {pipeline_id}")

    # separator
    sep = np.ones((target_h, 4, 3), dtype=np.uint8) * 200
    panel = np.hstack([h_img, sep, p_img])

    cv2.putText(
        panel,
        f"Procrustes={procrustes_dist:.3f}",
        (5, target_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 200, 255),
        1,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)


# Main shape stats computation


def _find_bmp(tooth_id: str, bmp_dirs: list[Path]) -> Path | None:
    """Search multiple directories for {tooth_id}.bmp, return first found."""
    for d in bmp_dirs:
        p = d / f"{tooth_id}.bmp"
        if p.exists():
            return p
    return None


def compute_shape_stats(
    matched: list[MatchedPair],
    bmp_dir: Path,
    bmp_dirs: list[Path] | None = None,
    n_harmonics: int = 20,
    overlay_dir: Path | None = None,
    max_overlays: int = 20,
) -> ShapeStats:
    """
    Compute Procrustes distances and ICC for all matched pairs.

    Parameters
    ----------
    matched      : aligned human-pipeline pairs
    bmp_dir      : primary directory for human BMP files
    bmp_dirs     : additional directories to search (searched after bmp_dir)
    overlay_dir  : if set, save side-by-side overlay images here
    max_overlays : maximum number of overlay images to save
    """
    all_bmp_dirs = [bmp_dir] + (bmp_dirs or [])

    stats = ShapeStats(n_pairs=len(matched))
    if not matched:
        return stats

    human_coeffs_list: list[np.ndarray] = []  # for ICC / PCA
    pipe_coeffs_list: list[np.ndarray] = []
    pair_labels: list[str] = []  # species for PCA colouring

    for pair in matched:
        pr = PairShapeResult(
            human_tooth_id=pair.human_tooth_id,
            pipeline_tooth_id=pair.pipeline_tooth_id,
            paper=pair.paper,
        )

        # Human BMP path, search all BMP dirs
        bmp_path = _find_bmp(pair.human_tooth_id, all_bmp_dirs)
        if bmp_path is None:
            pr.failure_reason = "human_bmp_missing"
            stats.pair_results.append(pr)
            stats.n_load_fail += 1
            continue

        # Pipeline crop path
        crop_path_str = pair.pipeline.get("meta_crop_path", "")
        if not crop_path_str:
            pr.failure_reason = "pipeline_crop_path_missing"
            stats.pair_results.append(pr)
            stats.n_load_fail += 1
            continue
        crop_path = Path(crop_path_str)
        if not crop_path.exists():
            pr.failure_reason = "pipeline_crop_not_on_disk"
            stats.pair_results.append(pr)
            stats.n_load_fail += 1
            continue

        h_result = _load_efd(bmp_path, n_harmonics)
        p_result = _load_efd(crop_path, n_harmonics)

        if h_result is None:
            pr.failure_reason = "human_efd_failed"
            stats.pair_results.append(pr)
            stats.n_load_fail += 1
            continue
        if p_result is None:
            pr.failure_reason = "pipeline_efd_failed"
            stats.pair_results.append(pr)
            stats.n_load_fail += 1
            continue

        h_coeffs, h_outline = h_result
        p_coeffs, p_outline = p_result

        pr.load_ok = True
        pr.procrustes_dist = _procrustes_dist_normalized(h_outline, p_outline)
        pr.human_n_points = 500
        pr.pipeline_n_points = 500

        human_coeffs_list.append(h_coeffs.flatten())
        pipe_coeffs_list.append(p_coeffs.flatten())
        pair_labels.append(pair.human.get("Species", "") or "")

        if overlay_dir is not None and len(stats.overlay_paths) < max_overlays:
            overlay_name = (
                f"{pair.paper}_{pair.human_tooth_id}_vs_{pair.pipeline_tooth_id}.jpg"
            )
            overlay_path = overlay_dir / overlay_name
            try:
                _save_overlay(
                    bmp_path,
                    crop_path,
                    overlay_path,
                    pair.human_tooth_id,
                    pair.pipeline_tooth_id,
                    pr.procrustes_dist,
                )
                stats.overlay_paths.append(str(overlay_path))
            except (
                cv2.error,
                OSError,
                ValueError,
                IndexError,
                AttributeError,
                TypeError,
            ):
                pass

        stats.pair_results.append(pr)

    stats.n_compared = sum(1 for pr in stats.pair_results if pr.load_ok)

    # Aggregate Procrustes distances
    dists = [pr.procrustes_dist for pr in stats.pair_results if pr.load_ok]
    if dists:
        dists_arr = np.array(dists)
        stats.procrustes_median = float(np.median(dists_arr))
        q25, q75 = np.percentile(dists_arr, [25, 75])
        stats.procrustes_iqr = float(q75 - q25)
        stats.procrustes_p90 = float(np.percentile(dists_arr, 90))

    # ICC(2,1) on PC scores
    if len(human_coeffs_list) >= 4:
        stats.icc_value, stats.icc_ci_low, stats.icc_ci_high, stats.icc_n_pairs = (
            _compute_icc(human_coeffs_list, pipe_coeffs_list)
        )

    # PCA downstream invariance
    if len(human_coeffs_list) >= 4:
        stats.pca_overlap_score = _pca_overlap(human_coeffs_list, pipe_coeffs_list)

    return stats


# ICC helper


def _compute_icc(
    h_vecs: list[np.ndarray],
    p_vecs: list[np.ndarray],
    n_pcs: int = 10,
) -> tuple[float, float, float, int]:
    """
    ICC(2,1) via scipy/numpy. Projects all coefficient vectors onto
    joint PCA space, then measures single-measurement ICC for each PC,
    returns weighted-average ICC (weighted by explained variance).

    Returns (icc_value, ci_low, ci_high, n_pairs).
    """
    import pingouin as pg
    import pandas as pd

    H = np.array(h_vecs)
    P = np.array(p_vecs)
    n = len(H)
    combined = np.vstack([H, P])
    combined -= combined.mean(0)

    _, _, Vt = np.linalg.svd(combined, full_matrices=False)
    n_pcs = min(n_pcs, Vt.shape[0], n - 1)
    if n_pcs < 1:
        return float("nan"), float("nan"), float("nan"), n

    H_proj = H @ Vt[:n_pcs].T
    P_proj = P @ Vt[:n_pcs].T

    icc_vals = []
    for pc_i in range(n_pcs):
        h_scores = H_proj[:, pc_i]
        p_scores = P_proj[:, pc_i]
        df = pd.DataFrame(
            {
                "target": list(range(n)) * 2,
                "rater": ["human"] * n + ["pipeline"] * n,
                "score": list(h_scores) + list(p_scores),
            }
        )
        try:
            icc_result = pg.intraclass_corr(
                data=df, targets="target", raters="rater", ratings="score"
            )
            # ICC(A,1) = two-way random, absolute agreement, single measure (= classic ICC2)
            mask = icc_result["Type"].isin(["ICC(A,1)", "ICC2"])
            if mask.sum() == 0:
                mask = (
                    icc_result["Type"] == icc_result["Type"].iloc[0]
                )  # fallback to first
            row = icc_result[mask].iloc[0]
            ci_col = "CI95" if "CI95" in icc_result.columns else "CI95%"
            ci = row[ci_col]
            icc_vals.append((float(row["ICC"]), float(ci[0]), float(ci[1])))
        except (AssertionError, ValueError, KeyError, IndexError, TypeError):
            # pingouin asserts at least 5 values; a PC with too few is skipped
            pass

    if not icc_vals:
        return float("nan"), float("nan"), float("nan"), n

    # Average across PCs (simple mean; could weight by variance)
    icc_mean = float(np.mean([v[0] for v in icc_vals]))
    ci_low = float(np.mean([v[1] for v in icc_vals]))
    ci_high = float(np.mean([v[2] for v in icc_vals]))
    return icc_mean, ci_low, ci_high, n


# PCA overlap helper


def _pca_overlap(
    h_vecs: list[np.ndarray],
    p_vecs: list[np.ndarray],
    n_pcs: int = 2,
) -> float:
    """
    Bhattacharyya coefficient on PC1/PC2 distributions of human vs pipeline.
    Score 1.0 = identical distributions; 0.0 = completely disjoint.
    """
    H = np.array(h_vecs)
    P = np.array(p_vecs)
    combined = np.vstack([H, P])
    combined -= combined.mean(0)

    _, _, Vt = np.linalg.svd(combined, full_matrices=False)
    n_pcs = min(n_pcs, Vt.shape[0])
    if n_pcs < 1:
        return float("nan")

    h_proj = H @ Vt[:n_pcs].T
    p_proj = P @ Vt[:n_pcs].T

    # Bhattacharyya via histogram overlap per PC, then geometric mean
    bc_scores = []
    for i in range(n_pcs):
        all_vals = np.concatenate([h_proj[:, i], p_proj[:, i]])
        lo, hi = all_vals.min(), all_vals.max()
        if hi == lo:
            bc_scores.append(1.0)
            continue
        bins = max(5, len(h_proj) // 3)
        edges = np.linspace(lo, hi, bins + 1)
        h_hist, _ = np.histogram(h_proj[:, i], bins=edges, density=False)
        p_hist, _ = np.histogram(p_proj[:, i], bins=edges, density=False)
        h_hist = h_hist / h_hist.sum() if h_hist.sum() > 0 else h_hist
        p_hist = p_hist / p_hist.sum() if p_hist.sum() > 0 else p_hist
        bc = float(np.sqrt(h_hist * p_hist).sum())
        bc_scores.append(bc)

    return float(np.prod(bc_scores) ** (1 / len(bc_scores)))
