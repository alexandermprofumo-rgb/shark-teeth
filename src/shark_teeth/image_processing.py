"""Extracts a tooth outline with OpenCV and proposes a rotation and mirroring for a
person to confirm.

Pipeline
--------
1. Load image → grayscale
2. Threshold (Otsu first, adaptive fallback) → binary mask
3. Connectivity check → flag images needing manual SHAPE slider tuning
4. Find largest contour (the tooth outline)
5. PCA on contour → principal-axis angle
6. Crown-vs-root heuristic → determine which end is the crown
7. Mirror heuristic → check if asymmetric crown points left (convention)
8. Return ProcessingResult with proposed rotation + mirror for human confirmation

Output
------
Calling save_bmp() writes the proposed-transform image as a BMP ready for SHAPE.
ALL transforms are PROPOSALS, the human must confirm before the file is kept.

SHAPE GUI automation (pywinauto / AutoHotkey) remains out of scope.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Connectivity: flag if the largest component covers < this fraction of the mask
_MIN_CONNECTIVITY_RATIO = 0.92

# Fraction of image height used to sample "crown region" for orientation check
_CROWN_SAMPLE_FRAC = 0.25

# Fraction of image height used to compare top/bottom densities
_DENSITY_SAMPLE_FRAC = 0.30


# Data class


@dataclass
class ProcessingResult:
    """Proposed transform for one tooth image, everything needs human sign-off."""

    contour: np.ndarray  # outline points (N×1×2)
    mask: np.ndarray  # binary mask (0/255)
    threshold_method: str  # "otsu" or "adaptive"
    needs_manual_tuning: bool  # True -> connectivity issues
    connectivity_note: str
    proposed_rotation_deg: float  # degrees CCW; apply before mirror
    crown_confidence: float  # 0–1; how confident the crown-up heuristic is
    proposed_mirror: bool  # True -> flip horizontally after rotation
    mirror_confidence: float  # 0–1
    bounding_box: tuple[int, int, int, int]  # x, y, w, h of contour
    notes: list[str] = field(default_factory=list)


# Loading


def load_image(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load an image from a file path, raw bytes, or existing ndarray."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        return img
    if isinstance(source, bytes):
        arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")
        return img
    raise TypeError(f"Unsupported source type: {type(source)}")


# Thresholding


def _threshold(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Return a binary mask (255 = tooth, 0 = background).

    Tooth images have a dark tooth on a light background, so THRESH_BINARY_INV
    (dark -> white = foreground) is the correct polarity.
    Falls back to adaptive thresholding if Otsu produces a degenerate mask.
    """
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coverage = mask.mean() / 255.0
    if coverage < 0.03 or coverage > 0.97:
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 5
        )
        log.debug("Otsu coverage=%.2f; switching to adaptive threshold", coverage)
        return adaptive, "adaptive"
    return mask, "otsu"


# Connectivity check


def check_connectivity(mask: np.ndarray) -> tuple[bool, str]:
    """
    Check whether the thresholded tooth is a single connected region.

    Returns (needs_manual_tuning, description).
    needs_manual_tuning=True means SHAPE may need slider adjustment to close gaps.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    if num_labels < 2:
        return True, "No foreground region found after thresholding"

    # Label 0 is background; find the largest foreground component
    fg_sizes = stats[1:, cv2.CC_STAT_AREA]  # skip background label
    total_fg = int(mask.sum() // 255)
    if total_fg == 0:
        return True, "Empty mask"

    largest = int(fg_sizes.max())
    ratio = largest / total_fg

    if ratio < _MIN_CONNECTIVITY_RATIO:
        n_components = num_labels - 1
        return True, (
            f"{n_components} disconnected region(s); largest covers {ratio:.0%} of mask — "
            "SHAPE slider tuning likely needed"
        )
    return False, f"Single connected component ({ratio:.0%} coverage)"


# Contour


def find_tooth_contour(mask: np.ndarray) -> np.ndarray:
    """Return the largest contour (by area) from the binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contours found in mask")
    return max(contours, key=cv2.contourArea)


# Orientation: principal axis


def _principal_axis_angle(contour: np.ndarray) -> float:
    """
    Return the angle (degrees, CCW from x-axis) of the contour's principal axis.
    Uses PCA on the contour point cloud.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = (centered.T @ centered) / len(centered)
    _, eigenvectors = np.linalg.eigh(cov)
    # Largest eigenvalue is eigenvectors[:, -1]
    principal = eigenvectors[:, -1]
    return float(np.degrees(np.arctan2(principal[1], principal[0])))


def _rotate_image_and_contour(
    img: np.ndarray,
    contour: np.ndarray,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate image and contour by angle_deg degrees CCW around the image center."""
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)  # cv2 uses CW convention
    rotated_img = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    pts = contour.reshape(-1, 2).astype(np.float64)
    ones = np.ones((len(pts), 1))
    pts_h = np.hstack([pts, ones])
    rotated_pts = (M @ pts_h.T).T
    rotated_contour = rotated_pts.astype(np.int32).reshape(-1, 1, 2)
    return rotated_img, rotated_contour


# Crown vs root heuristic


def _crown_is_at_top(mask: np.ndarray, contour: np.ndarray) -> tuple[bool, float]:
    """
    Estimate whether the crown (narrower, pointier end) is at the top.

    Strategy: compare pixel density in the top vs bottom fraction of the
    contour bounding box. The denser (wider) region is the root; the sparser
    (narrower) region is the crown. Crown should be at top.

    Returns (crown_at_top, confidence).
    """
    x, y, w, h = cv2.boundingRect(contour)
    sample_h = max(1, int(h * _DENSITY_SAMPLE_FRAC))

    top_strip = mask[y : y + sample_h, x : x + w]
    bottom_strip = mask[y + h - sample_h : y + h, x : x + w]

    top_density = float(top_strip.mean()) if top_strip.size > 0 else 0.0
    bottom_density = float(bottom_strip.mean()) if bottom_strip.size > 0 else 0.0
    total = top_density + bottom_density

    if total < 1e-6:
        return True, 0.0  # can't tell

    # Crown (sparser) should be at top -> top_density < bottom_density
    crown_at_top = top_density <= bottom_density
    confidence = abs(top_density - bottom_density) / total
    return crown_at_top, float(confidence)


# Mirror heuristic


def _crown_leans_left(mask: np.ndarray, contour: np.ndarray) -> tuple[bool, float]:
    """
    After rotating so the crown is at top, check whether the crown tip leans left.

    Convention: asymmetric crowns should lean LEFT (labial view standard).
    Returns (leans_left, confidence).
    """
    x, y, w, h = cv2.boundingRect(contour)
    if w < 2:
        return True, 0.0

    center_x = x + w / 2.0
    crown_h = max(1, int(h * _CROWN_SAMPLE_FRAC))
    crown_strip = mask[y : y + crown_h, x : x + w]

    ys, xs = np.where(crown_strip > 0)
    if len(xs) == 0:
        return True, 0.0

    centroid_x_local = float(xs.mean())  # relative to x
    centroid_x = centroid_x_local + x  # in image coordinates
    leans_left = centroid_x < center_x
    confidence = min(abs(centroid_x - center_x) / (w / 2.0), 1.0)
    return leans_left, float(confidence)


# Main pipeline


def process_image(source: str | Path | bytes | np.ndarray) -> ProcessingResult:
    """
    Full pipeline: load -> threshold -> connectivity -> contour -> orientation -> mirror.

    Parameters
    ----------
    source: File path, raw image bytes, or an existing numpy array (BGR).

    Returns
    -------
    ProcessingResult with proposed_rotation_deg and proposed_mirror.
    ALL proposals require human confirmation before saving the final BMP.
    """
    img = load_image(source)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    notes: list[str] = []

    # Threshold
    mask, thresh_method = _threshold(gray)

    # Connectivity
    needs_tuning, conn_note = check_connectivity(mask)
    if needs_tuning:
        notes.append(f"Connectivity issue: {conn_note}")

    # Largest contour
    contour = find_tooth_contour(mask)
    bbox = cv2.boundingRect(contour)  # (x, y, w, h)

    # Principal axis -> rotation to make tooth vertical
    axis_angle = _principal_axis_angle(contour)
    # angle of principal axis from x-axis; rotate so axis aligns with y-axis
    # If axis_angle is 80° (near vertical), rotate by -(80-90) = +10°
    # If axis_angle is 10° (near horizontal), rotate by -(10-90) = +80°
    rotation_to_vertical = -(axis_angle - 90.0)
    # Normalise to (-90, 90] range so we always take the short path
    while rotation_to_vertical > 90:
        rotation_to_vertical -= 180
    while rotation_to_vertical <= -90:
        rotation_to_vertical += 180

    # Apply rotation to check crown orientation
    rotated_img, rotated_contour = _rotate_image_and_contour(
        img, contour, rotation_to_vertical
    )
    rotated_gray = cv2.cvtColor(rotated_img, cv2.COLOR_BGR2GRAY)
    rotated_mask, _ = _threshold(rotated_gray)

    crown_up, crown_conf = _crown_is_at_top(rotated_mask, rotated_contour)
    if not crown_up:
        rotation_to_vertical += 180.0
        # Re-rotate with the flipped angle
        rotated_img, rotated_contour = _rotate_image_and_contour(
            img, contour, rotation_to_vertical
        )
        rotated_gray = cv2.cvtColor(rotated_img, cv2.COLOR_BGR2GRAY)
        rotated_mask, _ = _threshold(rotated_gray)
        notes.append("Crown detected at bottom → applied 180° flip")

    if crown_conf < 0.15:
        notes.append(
            f"Crown/root orientation uncertain (confidence={crown_conf:.2f}); please verify manually"
        )

    # Mirror heuristic
    leans_left, mirror_conf = _crown_leans_left(rotated_mask, rotated_contour)
    proposed_mirror = not leans_left  # if it leans right, we need to mirror

    if mirror_conf < 0.15:
        notes.append(
            f"Mirror direction uncertain (confidence={mirror_conf:.2f}); please verify manually"
        )

    return ProcessingResult(
        contour=contour,
        mask=mask,
        threshold_method=thresh_method,
        needs_manual_tuning=needs_tuning,
        connectivity_note=conn_note,
        proposed_rotation_deg=round(rotation_to_vertical, 2),
        crown_confidence=round(crown_conf, 3),
        proposed_mirror=proposed_mirror,
        mirror_confidence=round(mirror_conf, 3),
        bounding_box=bbox,
        notes=notes,
    )


# Transform application and BMP export


def apply_transform(
    source: str | Path | bytes | np.ndarray,
    result: ProcessingResult,
) -> np.ndarray:
    """
    Apply the proposed rotation and mirror to produce the final tooth image.
    Returns the transformed image as a BGR ndarray.
    """
    img = load_image(source)
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Rotate
    M = cv2.getRotationMatrix2D((cx, cy), -result.proposed_rotation_deg, 1.0)
    transformed = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

    # Mirror (horizontal flip)
    if result.proposed_mirror:
        transformed = cv2.flip(transformed, 1)

    return transformed


def apply_rotation_mirror(
    source: str | Path | bytes | np.ndarray,
    rotation_deg: float,
    mirror: bool,
) -> np.ndarray:
    """
    Apply a rotation and optional horizontal mirror without a full ProcessingResult.

    Convenience wrapper used by the review tool to finalise an approved crop.
    """
    img = load_image(source)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -rotation_deg, 1.0)
    rotated = cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return cv2.flip(rotated, 1) if mirror else rotated


def save_bmp(
    source: str | Path | bytes | np.ndarray,
    result: ProcessingResult,
    output_path: str | Path,
) -> Path:
    """
    Apply the proposed transform and save the result as a BMP.

    Parameters
    ----------
    source:      Original image (path, bytes, or ndarray).
    result:      ProcessingResult from process_image().
    output_path: Destination path (should end in .bmp).

    Returns
    -------
    Path to the written file.
    """
    transformed = apply_transform(source, result)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), transformed)
    if not ok:
        raise OSError(f"cv2.imwrite failed for {output_path}")
    log.info(
        "Saved BMP: %s (rotation=%.1f°, mirror=%s)",
        output_path,
        result.proposed_rotation_deg,
        result.proposed_mirror,
    )
    return output_path


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Propose orientation for a tooth image."
    )
    parser.add_argument("image", help="Path to the tooth image (JPEG, PNG, BMP, …)")
    parser.add_argument("--output", help="Save proposed BMP to this path (optional)")
    args = parser.parse_args()

    result = process_image(args.image)
    print(f"\nThreshold method : {result.threshold_method}")
    print(
        f"Connectivity     : {'needs tuning' if result.needs_manual_tuning else 'OK'}"
    )
    print(f"  → {result.connectivity_note}")
    print(
        f"Proposed rotation: {result.proposed_rotation_deg:+.1f}°  (confidence: {result.crown_confidence:.2f})"
    )
    print(
        f"Proposed mirror  : {result.proposed_mirror}  (confidence: {result.mirror_confidence:.2f})"
    )
    if result.notes:
        print("Notes:")
        for n in result.notes:
            print(f"  • {n}")

    if args.output:
        save_bmp(args.image, result, args.output)
        print(f"\nSaved → {args.output}")
    else:
        print("\n(Pass --output <path.bmp> to save the proposed transform)")
