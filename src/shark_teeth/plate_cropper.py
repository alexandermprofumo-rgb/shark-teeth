"""Cuts one tooth out of a plate of several specimens, using OpenCV to find shapes and
Gemini to locate the target label.

Pipeline (auto_crop=True)
-------------------------
1. Candidate detection (OpenCV): threshold + connected-components → candidate blobs
2. Target identification (Gemini Flash vision): localize the target label
3. Snap to nearest candidate blob, validates Gemini's answer against detected shapes
4. Refinement (OpenCV): contour-based extraction with proximity fragment grouping,
   edge-touch guard, and outside-mask painting → clean single-tooth silhouette
5. Condition classification (Gemini Flash-Lite): complete / worn / chipped / incomplete

Pipeline (auto_crop=False)
--------------------------
Skips steps 1–3. Uses caller-supplied manual_bbox directly. No Gemini call.

Design constraints
------------------
- Never silently trusts the auto-crop result. Always emits an overlay image for review.
- Low confidence / label not found / ambiguous / no snap match → needs_manual_crop=True.
- Manual path always works even when auto-crop is disabled or fails.
- Fragment grouping uses proximity zones, NOT morphological closing, genuine
  cusps/notches are preserved for downstream Elliptic Fourier Analysis.
- Orientation (rotation/mirror) is NOT done here, hand the crop to image_processing.
- excluded=True → skip auto-crop entirely (no Gemini call, success=False).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from shark_teeth.gemini_client import GeminiClient, FLASH, FLASH_LITE
from shark_teeth.image_processing import load_image

__all__ = [
    "crop_tooth_from_plate",
    "prefetch_plate_locations",
    "detect_blobs",
    "_normalized_to_pixels",
    "_refine_crop",
    "_background_color",
]

log = logging.getLogger(__name__)

# Thresholds

_MIN_BLOB_AREA = 2_000  # px², ignore tiny icons / noise
_SNAP_TOLERANCE = 0.30  # max snap distance as fraction of plate diagonal
_MIN_OVERLAP_RATIO = 0.20  # Gemini bbox must cover ≥ 20 % of the candidate blob
_DEFAULT_MARGIN = 10  # px margin around crop

_HIGH_SNAP_DIST = 0.10  # dist_frac < 10 % diagonal -> high confidence
_MED_SNAP_DIST = 0.20  # dist_frac < 20 % diagonal -> medium

# Fragments smaller than this (px²) are treated as noise or printed labels and
# never grouped into the tooth mask, prevents A/B/C annotations from contaminating
# the outline used for Elliptic Fourier Analysis.
_MIN_FRAG_AREA = 250

# Refinement constants

_ROI_EXPAND_PX = 30  # initial px expansion around blob bbox before contour search
_GROUP_GAP_PX = 15  # max px gap between components to include as one tooth
_MAX_EDGE_ITER = 4  # max ROI expansions when tooth mask touches ROI boundary
_EDGE_EXPAND_PX = 20  # px added each expansion iteration
_CROP_PAD_PX = 6  # px of padding added when cropping to tooth bounding box

# Locate-box-anchored crop constants
_LB_ROI_EXPAND = 14  # px margin around the locate box when building the ROI
_LB_MIN_AREA_FRAC = 0.015  # a component must cover ≥ this fraction of the locate box
_LB_MERGE_COVER = 0.30  # a neighbour box is "touching" if ≥ this much of it is
# covered by the target component (Otsu merged them)
_MIN_MASK_COVER = 0.03  # foreground fraction below this -> mask unreliable
_MAX_MASK_COVER = 0.90  # foreground fraction above this -> threshold unreliable


# Data classes


@dataclass
class CandidateBlob:
    """A foreground region detected by OpenCV connected-components."""

    blob_id: int
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def xywh(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class CropResult:
    """
    Result from crop_tooth_from_plate().

    Always review overlay_image (when present) before using the crop downstream.
    """

    success: bool
    cropped: np.ndarray | None  # BGR single-tooth crop, None if failed
    source_bbox: tuple[int, int, int, int] | None  # (x, y, w, h) in plate pixel coords
    confidence: str  # "high" / "medium" / "low" / "needs_manual_crop"
    needs_manual_crop: bool
    flag_reason: str | None
    overlay_image: np.ndarray | None  # plate with candidate boxes drawn; always review
    tooth_mask: np.ndarray | None = None  # binary mask (0/255) of tooth pixels in crop
    condition: str | None = None  # "complete"/"worn"/"chipped"/"incomplete"
    condition_needs_review: bool = False
    notes: list[str] = field(default_factory=list)


# Background detection


def _background_color(gray: np.ndarray) -> int:
    """
    Estimate background luminosity as the image's DOMINANT value (histogram mode).

    Corner sampling breaks on scanned plates: a black-background plate scanned with
    white page margins reads its corners as white, flips the threshold polarity, and
    makes the whole plate one blob (the wrong-crop / whole-plate failure). The mode
    is the value most pixels take, which is the true background (the black matte or
    the white sheet) regardless of margins.

    Returns 0–255; > 128 -> light background, ≤ 128 -> dark background.
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    return int(hist.argmax())


def _foreground_mask(gray: np.ndarray, bg: int) -> np.ndarray:
    """
    Binary foreground (tooth) mask with polarity from `bg`, tolerant of halftone.

    Scanned/dithered plates render teeth as a dot screen that Otsu shatters into
    thousands of tiny components; a size-scaled morphological close bridges the dots
    into solid teeth. Applied ONLY when fragmentation is high, so clean born-digital
    plates (few components) are left untouched and adjacent teeth are not merged.
    """
    flag = cv2.THRESH_BINARY_INV if bg > 128 else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    n_comp, _ = cv2.connectedComponents(mask)
    if n_comp > 400:  # halftone / heavy dithering
        k = max(7, (min(gray.shape) // 150) | 1)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        )
    return mask


# Step 1: Candidate blob detection


def detect_blobs(
    plate: np.ndarray,
    min_area: int = _MIN_BLOB_AREA,
) -> list[CandidateBlob]:
    """
    Threshold the plate and return connected-component blobs above min_area.

    Polarity is chosen from the dominant background (so scanned white margins
    do not flip it), halftone dithering is bridged, and the page-margin frame (a blob
    spanning nearly the whole image) is discarded so only teeth remain.
    """
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate.copy()
    H, W = gray.shape
    bg = _background_color(gray)
    mask = _foreground_mask(gray, bg)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs: list[CandidateBlob] = []

    for label in range(1, num_labels):  # label 0 is background
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        # Skip the scanned-page margin frame (spans nearly the whole image).
        if w > 0.92 * W and h > 0.92 * H:
            continue
        blobs.append(CandidateBlob(blob_id=label, x=x, y=y, w=w, h=h, area=area))
        log.debug("Blob %d: (%d,%d) %dx%d area=%d", label, x, y, w, h, area)

    log.info("Detected %d candidate blob(s) (min_area=%d)", len(blobs), min_area)
    return blobs


# Step 2: Gemini target identification

_LOCATE_SYSTEM = (
    "You are a paleontology research assistant analyzing scientific figure plates. "
    "Return ONLY valid JSON, no prose."
)

_LOCATE_PROMPT_TMPL = """\
This is a figure plate from a scientific paper. Each sub-figure shows one or more shark tooth specimens.

Caption for this plate: {caption}

Task: Locate the sub-figure or specimen labeled "{label}" in the plate image.

Return a JSON object with exactly these fields:
{{
  "found": true,
  "confidence": "high",
  "ambiguous": false,
  "bbox": [ymin, xmin, ymax, xmax],
  "notes": "brief description"
}}

Rules:
- "bbox" values are integers 0–1000, normalized so 0 = top / left edge, 1000 = bottom / right edge
- The bbox must tightly enclose ONLY the specific sub-figure "{label}" — not the whole plate
- If the bbox would cover more than half the plate area, set "found": false instead
- Set "found": false if you cannot locate label "{label}" with confidence
- Set "ambiguous": true if more than one region is a plausible match
- "confidence": "high" (unambiguous), "medium" (somewhat uncertain), "low" (guessing)
- If "found" is false, you may omit the "bbox" field
"""

_MAX_BBOX_PLATE_FRACTION = (
    0.25  # reject locate bbox if it covers more than this fraction of the plate
)


def _gemini_locate(
    plate: np.ndarray,
    target_label: str,
    caption_text: str,
    client: GeminiClient,
    cache=None,
) -> dict:
    """Call Gemini to get a bounding box for the target label. Returns {} on failure."""
    ok, buf = cv2.imencode(".jpg", plate)
    if not ok:
        log.error("Failed to JPEG-encode plate for Gemini")
        return {}

    img_bytes = buf.tobytes()

    if cache is not None:
        from shark_teeth.vision_cache import compound_hash

        content_hash = compound_hash(img_bytes, target_label.encode())
        cached = cache.get(content_hash, "locate")
        if cached is not None:
            log.debug("Cache hit for locate (label=%s)", target_label)
            return cached

    prompt = _LOCATE_PROMPT_TMPL.format(
        label=target_label,
        caption=caption_text[:800] if caption_text else "(not provided)",
    )
    raw = client.generate_json_with_images(
        prompt,
        [(img_bytes, "image/jpeg")],
        model=FLASH_LITE,
        system_instruction=_LOCATE_SYSTEM,
    )
    if not isinstance(raw, dict):
        log.warning("Gemini locate: unexpected response type %s", type(raw))
        return {}

    if cache is not None:
        cache.put(content_hash, "locate", raw)
    return raw


_LOCATE_WORKERS = 8  # parallel threads for per-label locate calls, the fallback for labels the holistic call misses

_LOCATE_ALL_VERSION = "v2"
_LOCATE_ALL_PROMPT = """\
This is a figure plate showing shark/ray tooth specimens. Each specimen has a printed
panel label next to it (a letter or number like A, B, C, 1, 2, 3, …).

Caption (context): {caption}

Return JSON: {{"panels": [{{"label": "A", "bbox": [ymin, xmin, ymax, xmax], "confidence": "high"}}, …]}}

Rules — read carefully, this must be spatially consistent:
- One entry for EVERY panel label visible on the plate.
- bbox integers 0–1000 (0=top/left, 1000=bottom/right), tightly around THAT panel's
  TOOTH (crown to root) — NOT the printed letter and NOT the scale bar.
- Each label must point at a DIFFERENT specimen: no two boxes may be centred on the
  same tooth. Scan the whole plate so every panel gets its own distinct tooth.
- Boxes MAY overlap when specimens are packed close together or physically touch. Box
  each tooth tightly WHERE IT ACTUALLY IS — do not shrink a box or shift it into empty
  space just to avoid overlapping a neighbour. Correct position beats separation.
- confidence: "high"/"medium"/"low" per panel.
"""


def _gemini_locate_all(
    plate: np.ndarray,
    caption_text: str,
    client: GeminiClient,
    cache=None,
) -> dict[str, dict]:
    """One holistic call: bbox for EVERY labelled panel on the plate.

    A single call that sees the whole layout produces spatially-consistent,
    non-overlapping boxes, unlike N independent per-label calls which cluster and
    collide in dense grids (the wrong-tooth-crop cause). Cached by plate bytes.
    Returns {label -> {found, bbox(0-1000), confidence, ...}}.
    """
    ok, buf = cv2.imencode(".jpg", plate)
    if not ok:
        return {}
    img_bytes = buf.tobytes()
    if cache is not None:
        from shark_teeth.vision_cache import compound_hash

        key = compound_hash(img_bytes, _LOCATE_ALL_VERSION.encode())
        cached = cache.get(key, "locate_all")
        if cached is not None:
            return cached
    try:
        raw = client.generate_json_with_images(
            _LOCATE_ALL_PROMPT.format(caption=(caption_text or "")[:800]),
            [(img_bytes, "image/jpeg")],
            model=FLASH,
            system_instruction=_LOCATE_SYSTEM,
        )
    except Exception as exc:
        log.warning("locate_all failed: %s", exc)
        return {}
    out: dict[str, dict] = {}
    panels = raw.get("panels") if isinstance(raw, dict) else None
    for p in panels or []:
        if not isinstance(p, dict):
            continue
        lbl = str(p.get("label", "")).strip()
        bb = p.get("bbox")
        if lbl and isinstance(bb, list) and len(bb) == 4:
            out[lbl] = {
                "found": True,
                "bbox": bb,
                "ambiguous": False,
                "confidence": p.get("confidence", "medium"),
                "notes": "holistic locate",
            }
    if cache is not None:
        cache.put(key, "locate_all", out)
    return out


def _match_panel(label: str, panels: dict[str, dict]) -> dict | None:
    """Resolve a caption Figure label (e.g. 'G', '4A', '2a') to a holistic panel box."""
    for cand in (
        label,
        label.upper(),
        label.lstrip("0123456789"),
        label.lstrip("0123456789").upper(),
    ):
        if cand and cand in panels:
            return panels[cand]
    return None


def prefetch_plate_locations(
    plate_info: dict,
    labels: list[str],
    caption_text: str,
    client: GeminiClient,
    cache=None,
    sub_panel_map: dict | None = None,  # kept for API compatibility, not used
) -> dict[str, dict]:
    """
    Locate every requested panel label on the plate.

    PRIMARY: one holistic call (`_gemini_locate_all`) that boxes all panels at once,
    which is spatially consistent (non-overlapping, correct grid cells). Independent
    per-label calls cluster/collide in dense grids and produced wrong-tooth crops.
    FALLBACK: legacy per-label `_gemini_locate` for any label the holistic call
    doesn't return.
    """
    if not labels:
        return {}

    plate = load_image(plate_info["bytes"])
    result: dict[str, dict] = {}

    # Primary: holistic all-panel localization.
    panels = _gemini_locate_all(plate, caption_text, client, cache)
    remaining: list[str] = []
    for lbl in labels:
        m = _match_panel(lbl, panels)
        if m is not None:
            result[lbl] = dict(m)
        else:
            remaining.append(lbl)

    # Fallback: per-label calls for whatever the holistic pass missed.
    if remaining:
        workers = min(_LOCATE_WORKERS, len(remaining))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _gemini_locate, plate, lbl, caption_text, client, cache
                ): lbl
                for lbl in remaining
            }
            for fut in as_completed(futures):
                lbl = futures[fut]
                try:
                    result[lbl] = fut.result()
                except Exception as exc:
                    log.warning(
                        "prefetch_plate_locations: locate failed for %s: %s", lbl, exc
                    )
                    result[lbl] = {}

    # Second pass: labels where locate returned found=False, retry with the
    # stripped label ("2A" -> "A") in case the plate shows only the suffix.
    # F-D: if two labels strip to the same suffix (e.g. "2A" and "3A" -> "A"),
    # we cannot tell which one Gemini's "A" result belongs to.  Skip the retry
    # for ALL originals that share that stripped suffix so they go to manual crop
    # rather than silently receiving the same bbox.
    retry: dict[str, str] = {}  # orig_label -> stripped_label (unique stripped only)
    stripped_count: dict[str, int] = {}
    for lbl, resp in result.items():
        if not resp.get("found"):
            stripped = lbl.lstrip("0123456789")
            if stripped and stripped != lbl:
                stripped_count[stripped] = stripped_count.get(stripped, 0) + 1
                retry[lbl] = stripped

    # Remove any orig whose stripped suffix is ambiguous (shared by >1 original)
    retry = {orig: s for orig, s in retry.items() if stripped_count[s] == 1}

    if retry:
        log.debug(
            "prefetch: retrying %d labels with stripped suffix (%s)",
            len(retry),
            list(retry.values()),
        )
        with ThreadPoolExecutor(max_workers=min(_LOCATE_WORKERS, len(retry))) as pool:
            futures2 = {
                pool.submit(_gemini_locate, plate, s, caption_text, client, cache): orig
                for orig, s in retry.items()
            }
            for fut in as_completed(futures2):
                orig = futures2[fut]
                try:
                    resp = fut.result()
                    if resp.get("found"):
                        result[orig] = resp
                except Exception as exc:
                    log.warning("prefetch retry failed for %s: %s", orig, exc)

    log.debug(
        "prefetch_plate_locations: %d labels done (holistic=%d, fallback=%d)",
        len(labels),
        len(labels) - len(remaining),
        len(remaining),
    )
    return result


def _normalized_to_pixels(
    bbox_0_1000: list[int],
    plate_h: int,
    plate_w: int,
) -> tuple[int, int, int, int]:
    """Convert Gemini [ymin, xmin, ymax, xmax] in 0–1000 -> (x, y, w, h) pixels."""
    ymin, xmin, ymax, xmax = bbox_0_1000
    x = int(xmin / 1000 * plate_w)
    y = int(ymin / 1000 * plate_h)
    w = max(1, int((xmax - xmin) / 1000 * plate_w))
    h = max(1, int((ymax - ymin) / 1000 * plate_h))
    return (x, y, w, h)


# Geometry helpers


def _overlap_ratio(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Fraction of box_a's area that is covered by box_b (0.0 – 1.0)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    area_a = aw * ah
    return (ix * iy) / area_a if area_a > 0 else 0.0


# Step 3: Snap Gemini bbox to nearest candidate blob


def _snap_to_blob(
    gemini_xywh: tuple[int, int, int, int],
    candidates: list[CandidateBlob],
    plate_h: int,
    plate_w: int,
    snap_tolerance: float = _SNAP_TOLERANCE,
    min_overlap: float = _MIN_OVERLAP_RATIO,
) -> tuple[CandidateBlob | None, float, str]:
    """
    Find the candidate blob that best matches the Gemini bounding box.

    Scoring combines spatial proximity and overlap. A candidate is rejected if:
      - Its center is farther than snap_tolerance × diagonal
      - Fewer than min_overlap of the Gemini bbox falls inside it

    Returns (best_blob, dist_frac, confidence_str).
    best_blob is None if no valid match found.
    """
    if not candidates:
        return None, 1.0, "needs_manual_crop"

    diagonal = (plate_h**2 + plate_w**2) ** 0.5
    gx, gy, gw, gh = gemini_xywh
    gcx = gx + gw / 2.0
    gcy = gy + gh / 2.0

    def _accept_overlap(blob: CandidateBlob) -> float:
        """Best available overlap evidence that `blob` is the tooth the box points at.

        Gemini frequently draws a LOOSE box (tooth + label glyph + whitespace) or
        boxes the label beside the tooth.  Judging only by intersection/box_area
        then reads low even when the tooth blob sits squarely inside the box, so a
        correct localization was being sent to manual crop.  Take the max of:
          - intersection / box_area   (tight box around the tooth)
          - intersection / blob_area  (tight tooth blob inside a loose box)
        and treat blob-centroid-inside-box as full containment.
        """
        bx, by, bw, bh = blob.xywh()
        ov_box = _overlap_ratio(gemini_xywh, blob.xywh())  # int / box_area
        ov_blob = _overlap_ratio(blob.xywh(), gemini_xywh)  # int / blob_area
        centroid_in = (gx <= blob.cx <= gx + gw) and (gy <= blob.cy <= gy + gh)
        return max(ov_box, ov_blob, 1.0 if centroid_in else 0.0)

    best_blob: CandidateBlob | None = None
    best_score = -1.0
    best_dist = 1.0

    for blob in candidates:
        dist = ((blob.cx - gcx) ** 2 + (blob.cy - gcy) ** 2) ** 0.5
        dist_frac = dist / diagonal
        if dist_frac > snap_tolerance:
            continue
        score = _accept_overlap(blob) - 0.3 * dist_frac
        if score > best_score:
            best_score = score
            best_blob = blob
            best_dist = dist_frac

    if best_blob is None:
        return None, 1.0, "needs_manual_crop"

    overlap = _accept_overlap(best_blob)
    if overlap < min_overlap:
        log.warning("Best blob overlap %.2f < min threshold %.2f", overlap, min_overlap)
        return None, best_dist, "needs_manual_crop"

    if best_dist < _HIGH_SNAP_DIST:
        conf = "high"
    elif best_dist < _MED_SNAP_DIST:
        conf = "medium"
    else:
        conf = "low"

    return best_blob, best_dist, conf


# Step 4: contour-based tooth extraction


def _group_fragments(
    binary: np.ndarray,
    dominant_mask: np.ndarray,
    labels: np.ndarray,
    num_labels: int,
    gap_px: int,
) -> np.ndarray:
    """
    Add foreground components to the tooth group if any pixel of that component
    is within gap_px pixels of the dominant component.

    The dominant mask is dilated ONLY to determine membership, dilated pixels
    are never written to the output. This preserves genuine cusps and notches
    for downstream Elliptic Fourier Analysis.
    """
    if gap_px <= 0:
        return dominant_mask.copy()
    ksize = 2 * gap_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    attraction_zone = cv2.dilate(dominant_mask, kernel)

    composite = dominant_mask.copy()
    for lbl in range(1, num_labels):
        if np.any(dominant_mask[labels == lbl]):
            continue  # this label IS the dominant component
        frag = (labels == lbl).astype(np.uint8) * 255
        if int(np.count_nonzero(frag)) < _MIN_FRAG_AREA:
            continue  # too small to be a tooth fragment, likely noise or a printed label
        if np.any(cv2.bitwise_and(frag, attraction_zone)):
            composite = cv2.bitwise_or(composite, frag)

    return composite


def _extract_tooth_mask(
    roi_gray: np.ndarray,
    bg_value: int,
) -> tuple[np.ndarray, bool, str]:
    """
    Threshold the ROI and build a composite binary mask of the tooth.

    The dominant component is the largest foreground region weighted toward the
    ROI center. Nearby fragments (< _GROUP_GAP_PX pixels away) are included
    without morphological closing.

    Returns (mask_255, ok, note). mask_255.dtype == uint8, same shape as roi_gray.
    ok=False means the mask is unreliable and should trigger a manual-crop flag.
    """
    binary = _foreground_mask(roi_gray, bg_value)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if num_labels < 2:
        return np.zeros_like(roi_gray), False, "No foreground found in ROI"

    roi_cy = roi_gray.shape[0] / 2.0
    roi_cx = roi_gray.shape[1] / 2.0
    max_dist = ((roi_gray.shape[0] ** 2 + roi_gray.shape[1] ** 2) ** 0.5) / 2.0

    best_label = -1
    best_score = -1.0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx, cy = centroids[lbl]
        dist = ((cx - roi_cx) ** 2 + (cy - roi_cy) ** 2) ** 0.5
        score = area / (1.0 + dist / max(max_dist, 1.0))
        if score > best_score:
            best_score = score
            best_label = lbl

    if best_label < 0:
        return np.zeros_like(roi_gray), False, "No dominant component found"

    dominant_mask = (labels == best_label).astype(np.uint8) * 255
    composite = _group_fragments(
        binary, dominant_mask, labels, num_labels, _GROUP_GAP_PX
    )

    coverage = float(np.count_nonzero(composite)) / composite.size
    if coverage < _MIN_MASK_COVER:
        return composite, False, f"Mask coverage too low ({coverage:.1%})"
    if coverage > _MAX_MASK_COVER:
        return (
            composite,
            False,
            f"Mask coverage too high ({coverage:.1%}) — threshold unreliable",
        )

    return composite, True, f"Tooth mask: {coverage:.1%} coverage"


def _mask_touches_edge(mask: np.ndarray) -> bool:
    """True if any foreground pixel sits on the outermost row or column."""
    return bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any()
    )


def _refine_crop(
    plate: np.ndarray,
    init_bbox: tuple[int, int, int, int],
    bg: int,
    roi_expand: int = _ROI_EXPAND_PX,
    group_gap: int = _GROUP_GAP_PX,
    max_iter: int = _MAX_EDGE_ITER,
    edge_expand: int = _EDGE_EXPAND_PX,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple | None, list[str], bool]:
    """
    Extract a clean single-tooth crop from the plate.

    1. Expand the blob bbox to form an ROI.
    2. Threshold + group fragments (proximity-based, preserving concavities).
    3. If the tooth mask touches the ROI boundary, expand and retry.
    4. Paint everything outside the tooth mask with the background color.
    5. Crop to tooth bounding box + _CROP_PAD_PX padding.

    Returns (cropped_image, tooth_mask, final_bbox_in_plate, notes, success).
    On failure returns (None, None, None, notes, False).
    """
    h_plate, w_plate = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    notes: list[str] = []

    tx, ty, tw, th = init_bbox
    expand = roi_expand

    x1 = y1 = x2 = y2 = 0
    mask: np.ndarray | None = None

    for iteration in range(max_iter + 1):
        x1 = max(0, tx - expand)
        y1 = max(0, ty - expand)
        x2 = min(w_plate, tx + tw + expand)
        y2 = min(h_plate, ty + th + expand)

        roi_gray = gray[y1:y2, x1:x2]
        mask, ok, note = _extract_tooth_mask(roi_gray, bg)

        if not ok:
            notes.append(f"Mask extraction failed: {note}")
            return None, None, None, notes, False

        if not _mask_touches_edge(mask):
            notes.append(note)
            break

        if iteration == max_iter:
            notes.append(f"Tooth still touches ROI edge after {max_iter} expansions")
            return None, None, None, notes, False

        notes.append(f"Tooth touches ROI edge — expanding (iter {iteration + 1})")
        expand += edge_expand

    assert mask is not None

    coords = cv2.findNonZero(mask)
    if coords is None:
        notes.append("Empty tooth mask after extraction")
        return None, None, None, notes, False

    mx, my, mw, mh = cv2.boundingRect(coords)
    final_bbox = (x1 + mx, y1 + my, mw, mh)

    # Paint outside the tooth mask with the background color
    roi_color = plate[y1:y2, x1:x2].copy()
    fill_val: tuple | int = (bg, bg, bg) if roi_color.ndim == 3 else int(bg)
    roi_color[mask == 0] = fill_val  # type: ignore[index]

    # Crop to tooth bounding box with padding
    pad = _CROP_PAD_PX
    cx1 = max(0, mx - pad)
    cy1 = max(0, my - pad)
    cx2 = min(roi_color.shape[1], mx + mw + pad)
    cy2 = min(roi_color.shape[0], my + mh + pad)
    cropped = roi_color[cy1:cy2, cx1:cx2]
    crop_mask = mask[cy1:cy2, cx1:cx2]

    notes.append(
        f"Tooth extracted: {mw}×{mh}px, "
        f"ROI expanded {expand - roi_expand}px beyond initial margin"
    )
    return cropped, crop_mask, final_bbox, notes, True


# Step 4 (primary): locate-box-anchored crop with touching-tooth split


def _expand_box(
    box: tuple[int, int, int, int], m: int, w: int, h: int
) -> tuple[int, int, int, int]:
    x, y, bw, bh = box
    x1 = max(0, x - m)
    y1 = max(0, y - m)
    x2 = min(w, x + bw + m)
    y2 = min(h, y + bh + m)
    return (x1, y1, x2 - x1, y2 - y1)


def _boxes_intersect(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _intersection_area(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes (enclosed background) so a tooth outline is solid."""
    h, w = mask.shape
    ff = mask.copy()
    m2 = np.zeros((h + 2, w + 2), np.uint8)
    for sy, sx in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        if mask[sy, sx] == 0:
            cv2.floodFill(ff, m2, (sx, sy), 255)
            break
    holes = cv2.bitwise_not(ff)
    return cv2.bitwise_or(mask, holes)


def _nearest_fg(mask: np.ndarray, cx: float, cy: float) -> tuple[int, int] | None:
    """(x, y) of the foreground pixel nearest (cx, cy), or None if mask empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    i = int(((xs - cx) ** 2 + (ys - cy) ** 2).argmin())
    return int(xs[i]), int(ys[i])


def _crop_by_locate_boxes(
    plate: np.ndarray,
    target_box: tuple[int, int, int, int],
    competitor_boxes: list[tuple[int, int, int, int]],
    bg: int,
    roi_expand: int = _LB_ROI_EXPAND,
    pad: int = _CROP_PAD_PX,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple | None, list[str], bool, bool]:
    """
    Crop one tooth anchored on ITS OWN Gemini locate box, splitting it from any
    neighbouring tooth that global Otsu merged into the same blob.

    This replaces "snap the box to a globally-detected blob then refine": on dense
    plates that snap grabbed the wrong/merged blob (wrong-tooth and misaligned
    crops) or found nothing (missing crops). Here the target is chosen by overlap
    with its own locate box, and touching neighbours are separated by a marker-
    controlled watershed seeded from every tooth's box, so touching teeth each get
    a clean, correctly-attributed crop.

    Returns (cropped, tooth_mask, final_bbox_in_plate, notes, ok, was_split).
    """
    H, W = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    tx, ty, tw, th = target_box
    notes: list[str] = []
    if tw < 4 or th < 4:
        return None, None, None, ["locate box too small"], False, False

    # Neighbours that could physically touch the target (intersect its expanded box).
    exp_t = _expand_box(target_box, roi_expand, W, H)
    near = [c for c in competitor_boxes if c is not None and _boxes_intersect(exp_t, c)]

    # ROI = union(target, touching neighbours) + margin, so a merged blob is fully
    # inside the ROI and can be split.
    boxes = [target_box] + near
    ux1 = min(b[0] for b in boxes)
    uy1 = min(b[1] for b in boxes)
    ux2 = max(b[0] + b[2] for b in boxes)
    uy2 = max(b[1] + b[3] for b in boxes)
    x1 = max(0, ux1 - roi_expand)
    y1 = max(0, uy1 - roi_expand)
    x2 = min(W, ux2 + roi_expand)
    y2 = min(H, uy2 + roi_expand)
    roi_color = plate[y1:y2, x1:x2].copy()
    roi_gray = gray[y1:y2, x1:x2]
    rh, rw = roi_gray.shape
    if rh < 4 or rw < 4:
        return None, None, None, ["ROI too small"], False, False

    binm = _fill_holes(_foreground_mask(roi_gray, bg))

    tb_roi = (tx - x1, ty - y1, tw, th)  # target box in ROI coords
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binm)
    if num < 2:
        return None, None, None, ["no foreground in locate ROI"], False, False

    # Target component = the one covering the most of the target locate box.
    tb_area = max(1, tw * th)
    min_area = max(_MIN_FRAG_AREA, int(_LB_MIN_AREA_FRAC * tb_area))
    best_lbl, best_cover = -1, 0.0
    for lbl in range(1, num):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < min_area:
            continue
        cbox = (
            int(stats[lbl, cv2.CC_STAT_LEFT]),
            int(stats[lbl, cv2.CC_STAT_TOP]),
            int(stats[lbl, cv2.CC_STAT_WIDTH]),
            int(stats[lbl, cv2.CC_STAT_HEIGHT]),
        )
        cover = _intersection_area(cbox, tb_roi) / tb_area
        if cover > best_cover:
            best_cover, best_lbl = cover, lbl
    if best_lbl < 0:
        return (
            None,
            None,
            None,
            ["no tooth component overlaps the locate box"],
            False,
            False,
        )

    tooth = (labels == best_lbl).astype(np.uint8) * 255

    # Which neighbour boxes does this component bleed into? Those teeth are touching
    # (Otsu merged them), so we must split.
    touching = []
    for c in near:
        cbx, cby = c[0] - x1, c[1] - y1
        sub = tooth[max(0, cby) : cby + c[3], max(0, cbx) : cbx + c[2]]
        if sub.size and float((sub > 0).mean()) >= _LB_MERGE_COVER:
            touching.append(c)

    was_split = False
    if touching:
        markers = np.zeros((rh, rw), np.int32)
        seed_r = max(2, int(0.03 * min(rw, rh)))
        seeds = [target_box] + touching
        placed = 0
        for i, b in enumerate(seeds, start=1):
            bcx = (b[0] - x1) + b[2] / 2.0
            bcy = (b[1] - y1) + b[3] / 2.0
            sp = _nearest_fg(tooth, bcx, bcy)
            if sp is not None:
                cv2.circle(markers, sp, seed_r, i, -1)
                placed += 1
        if placed >= 2:
            markers[binm == 0] = len(seeds) + 1  # background seed
            cv2.watershed(roi_color, markers)
            split = ((markers == 1) & (binm > 0)).astype(np.uint8) * 255
            if int(np.count_nonzero(split)) >= min_area:
                tooth = split
                was_split = True
                notes.append(
                    f"split from {len(touching)} touching neighbour(s) via watershed"
                )
            else:
                notes.append(
                    "watershed split produced empty target — kept merged component"
                )

    # Keep only the target's largest connected piece (watershed can leave specks).
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(tooth)
    if n2 >= 2:
        keep = 1 + int(np.argmax([st2[i, cv2.CC_STAT_AREA] for i in range(1, n2)]))
        tooth = (lab2 == keep).astype(np.uint8) * 255

    coords = cv2.findNonZero(tooth)
    if coords is None:
        return None, None, None, notes + ["empty tooth mask"], False, was_split
    mx, my, mw, mh = cv2.boundingRect(coords)

    roi_color[tooth == 0] = (bg, bg, bg) if roi_color.ndim == 3 else bg
    cx1 = max(0, mx - pad)
    cy1 = max(0, my - pad)
    cx2 = min(rw, mx + mw + pad)
    cy2 = min(rh, my + mh + pad)
    cropped = roi_color[cy1:cy2, cx1:cx2]
    crop_mask = tooth[cy1:cy2, cx1:cx2]
    final_bbox = (x1 + mx, y1 + my, mw, mh)
    notes.append(f"locate-box crop {mw}x{mh}px (box cover {best_cover:.2f})")
    return cropped, crop_mask, final_bbox, notes, True, was_split


# Step 5: Condition classification

_CONDITION_SYSTEM = (
    "You are a paleontology assistant classifying fossil shark tooth preservation. "
    "Return ONLY valid JSON, no prose."
)

_CONDITION_PROMPT = """\
Examine this shark tooth image and classify its preservation condition.

Return exactly:
{"condition": "...", "confidence": "high" | "medium" | "low", "notes": "one sentence"}

Condition values:
- "complete"    — crown and root both fully intact; no chips, breaks, or significant wear
- "worn"        — obvious erosion or wear on crown or root, but tooth is otherwise whole
- "chipped"     — one or more chips or cracks visible on crown or root
- "incomplete"  — significant portion missing (broken root, fragment only, etc.)
"""


def _classify_condition(
    crop_img: np.ndarray,
    client: GeminiClient,
) -> dict:
    """Ask Gemini Flash-Lite to classify tooth preservation condition."""
    ok, buf = cv2.imencode(".jpg", crop_img)
    if not ok:
        return {"condition": None, "confidence": "low", "notes": "JPEG encoding failed"}
    raw = client.generate_json_with_images(
        _CONDITION_PROMPT,
        [(buf.tobytes(), "image/jpeg")],
        model=FLASH_LITE,
        system_instruction=_CONDITION_SYSTEM,
    )
    if not isinstance(raw, dict):
        return {"condition": None, "confidence": "low", "notes": "parse failed"}
    return raw


# Overlay for review


def _crop_is_degenerate(
    cropped: np.ndarray,
    tooth_mask: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Detect a clearly-unusable crop (near-empty, sliver, or blank).

    Returns (is_degenerate, reason). Conservative, only fires on gross failures,
    not on a right-tooth-but-imperfect-outline (which no image heuristic can tell
    from a good crop; that is left for human review).
    """
    if cropped is None or cropped.size == 0:
        return True, "empty crop"
    h, w = cropped.shape[:2]
    if h < 8 or w < 8:
        return True, f"tiny crop {w}x{h}"
    aspect = max(h, w) / max(1, min(h, w))
    if aspect >= 6.0:
        return True, f"sliver (aspect {aspect:.1f})"
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped
    if tooth_mask is not None and tooth_mask.size:
        cover = float((tooth_mask > 0).mean())
    else:
        _, _bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cover = float(min((_bw > 0).mean(), (_bw == 0).mean()))
    if cover < 0.05:
        return True, f"near-empty (foreground {cover:.2f})"
    if float(gray.std()) < 8.0:
        return True, "near-blank (no contrast)"
    # Multi-tooth guard: a good crop is ONE tooth. Threshold the CROP IMAGE (not the
    # mask, a neighbour tooth swept into the ROI sits OUTSIDE the mask yet is still
    # visible). If a second foreground component is comparable in size to the largest
    # (a neighbouring tooth or a scale bar), the crop spans more than one object and
    # is not usable as-is, flag it so it surfaces for review instead of passing.
    _, fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (fg > 0).astype(np.uint8)
    if fg.mean() > 0.5:  # light foreground -> invert so teeth are 1
        fg = 1 - fg
    n_c, _l, c_stats, _ct = cv2.connectedComponentsWithStats(fg)
    if n_c >= 3:
        areas = sorted(
            (int(c_stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_c)), reverse=True
        )
        # A second SEPARATE object at least half the size of the main one is a real
        # neighbour tooth (not a serration or a small scale bar). Half-size keeps
        # single notched/serrated teeth, one component, from tripping the guard.
        if len(areas) >= 2 and areas[1] >= 0.5 * areas[0]:
            return (
                True,
                f"multi-object crop (2nd blob {areas[1] / max(1, areas[0]):.0%} of main)",
            )
    return False, ""


def draw_overlay(
    plate: np.ndarray,
    candidates: list[CandidateBlob],
    target_bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """
    Return a copy of the plate with:
      - All candidate blobs outlined in gray
      - The chosen target bbox outlined in green (if provided)

    Intended to be saved alongside the crop for human review.
    """
    overlay = plate.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    for blob in candidates:
        cv2.rectangle(
            overlay,
            (blob.x, blob.y),
            (blob.x + blob.w, blob.y + blob.h),
            (160, 160, 160),
            2,
        )
        cv2.putText(
            overlay,
            f"#{blob.blob_id}",
            (blob.x + 3, blob.y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 100, 100),
            1,
        )

    if target_bbox is not None:
        tx, ty, tw, th = target_bbox
        cv2.rectangle(overlay, (tx, ty), (tx + tw, ty + th), (0, 210, 0), 3)

    return overlay


# Main entry point


def crop_tooth_from_plate(
    plate_source: str | Path | bytes | np.ndarray,
    target_label: str,
    caption_text: str = "",
    client: GeminiClient | None = None,
    auto_crop: bool = False,
    manual_bbox: tuple[int, int, int, int] | None = None,
    min_blob_area: int = _MIN_BLOB_AREA,
    margin: int = _DEFAULT_MARGIN,
    snap_tolerance: float = _SNAP_TOLERANCE,
    excluded: bool = False,
    cache=None,
    prefetched_locate: dict | None = None,
) -> CropResult:
    """
    Extract a single tooth crop from a plate image.

    Parameters
    ----------
    plate_source:   File path, bytes, or ndarray of the plate (BGR).
    target_label:   Sub-figure label to locate (e.g. "2a", "Fig. 3").
    caption_text:   Caption text from the paper; helps Gemini interpret labels.
    client:         GeminiClient. Required when auto_crop=True.
    auto_crop:      True  -> run the full detection pipeline (needs a client).
                    False -> use manual_bbox directly; no Gemini call.
    manual_bbox:    (x, y, w, h) in plate pixels. Required when auto_crop=False.
    min_blob_area:  Minimum blob area for candidate detection (step 1).
    margin:         Pixel margin added around manual crop box.
    snap_tolerance: Max snap distance as fraction of plate diagonal (step 3).
    excluded:       If True, skip auto-crop entirely (tooth was excluded at screening).

    Returns
    -------
    CropResult.  ALL crops must be reviewed before use downstream.
    - overlay_image is always generated for auto_crop=True (review it).
    - needs_manual_crop=True means the result must NOT be used automatically.
    - condition / condition_needs_review are set when classification succeeds.
    """
    # Exclusion gate
    if excluded:
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=False,
            flag_reason="Tooth excluded from screening — auto-crop skipped",
            overlay_image=None,
            notes=["Tooth was excluded at metadata screening stage; no crop attempted"],
        )

    plate = load_image(plate_source)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate.copy()
    bg = _background_color(gray)
    h_plate, w_plate = plate.shape[:2]
    notes: list[str] = []

    # Manual path
    if not auto_crop:
        if manual_bbox is None:
            return CropResult(
                success=False,
                cropped=None,
                source_bbox=None,
                confidence="needs_manual_crop",
                needs_manual_crop=True,
                flag_reason="auto_crop=False but no manual_bbox provided",
                overlay_image=None,
                notes=["Provide manual_bbox or enable auto_crop"],
            )
        # Segment the tooth inside the drawn box and erase everything else (adjacent
        # teeth, scale bars, labels), the same background painting the auto path
        # does, so a manual crop is a clean single tooth, not a raw rectangle.
        lb_cropped, lb_mask, lb_bbox, lb_notes, lb_ok, _split = _crop_by_locate_boxes(
            plate, manual_bbox, [], bg
        )
        if lb_ok and lb_cropped is not None:
            _bad, _ = _crop_is_degenerate(lb_cropped, lb_mask)
            if not _bad:
                return CropResult(
                    success=True,
                    cropped=lb_cropped,
                    source_bbox=lb_bbox,
                    confidence="high",
                    needs_manual_crop=False,
                    flag_reason=None,
                    overlay_image=None,
                    tooth_mask=lb_mask,
                    notes=["Manual crop (background erased)"] + lb_notes,
                )
        # Fallback: segmentation could not isolate a single tooth, return the raw
        # rectangle the reviewer drew so their crop still lands.
        tx, ty, tw, th = manual_bbox
        x1 = max(0, tx - margin)
        y1 = max(0, ty - margin)
        x2 = min(w_plate, tx + tw + margin)
        y2 = min(h_plate, ty + th + margin)
        cropped = plate[y1:y2, x1:x2].copy()
        return CropResult(
            success=True,
            cropped=cropped,
            source_bbox=manual_bbox,
            confidence="high",
            needs_manual_crop=False,
            flag_reason=None,
            overlay_image=None,
            notes=[
                "Manual crop (raw — could not isolate a single tooth to erase background)"
            ],
        )

    # Auto-crop path
    if client is None:
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=True,
            flag_reason="auto_crop=True requires a GeminiClient",
            overlay_image=None,
        )

    # Step 1: detect candidate blobs
    candidates = detect_blobs(plate, min_area=min_blob_area)
    if not candidates:
        overlay = draw_overlay(plate, [])
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=True,
            flag_reason="No candidate blobs detected in plate",
            overlay_image=overlay,
            notes=["Check image quality or whether background is near-uniform"],
        )

    # Step 2: Gemini localization (use pre-fetched batch result when available)
    if prefetched_locate is not None and target_label in prefetched_locate:
        gemini_resp = prefetched_locate[target_label]
        log.debug("Using pre-fetched locate result for label '%s'", target_label)
    else:
        gemini_resp = _gemini_locate(
            plate, target_label, caption_text, client, cache=cache
        )

    if not gemini_resp.get("found", False):
        overlay = draw_overlay(plate, candidates)
        notes.append(gemini_resp.get("notes", "") or "")
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=True,
            flag_reason=f"Gemini could not locate label '{target_label}'",
            overlay_image=overlay,
            notes=notes,
        )

    if gemini_resp.get("ambiguous", False):
        notes.append("Gemini flagged multiple plausible matches (ambiguous=true)")
        log.warning("Gemini: ambiguous match for label '%s'", target_label)

    raw_bbox = gemini_resp.get("bbox")
    if not raw_bbox or len(raw_bbox) != 4:
        overlay = draw_overlay(plate, candidates)
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=True,
            flag_reason="Gemini response missing or malformed bbox",
            overlay_image=overlay,
        )

    gemini_xywh = _normalized_to_pixels(raw_bbox, h_plate, w_plate)
    log.info("Gemini bbox (pixels): x=%d y=%d w=%d h=%d", *gemini_xywh)

    # Reject bbox that covers most of the plate, Gemini returned a whole-plate fallback
    gx, gy, gw, gh = gemini_xywh
    bbox_frac = (gw * gh) / max(1, w_plate * h_plate)
    if bbox_frac > _MAX_BBOX_PLATE_FRACTION:
        log.warning(
            "Locate bbox too large (%.0f%% of plate) for label '%s' — treating as not found",
            100 * bbox_frac,
            target_label,
        )
        overlay = draw_overlay(plate, candidates)
        return CropResult(
            success=False,
            cropped=None,
            source_bbox=None,
            confidence="needs_manual_crop",
            needs_manual_crop=True,
            flag_reason=f"Locate bbox covers {100 * bbox_frac:.0f}% of plate — label '{target_label}' not precisely located",
            overlay_image=overlay,
            notes=notes,
        )

    # Competitor locate boxes (other labels on this plate), used to detect and
    # split Otsu-merged touching teeth and as a recovery anchor.
    competitor_boxes: list[tuple[int, int, int, int]] = []
    if prefetched_locate:
        for _lbl, _resp in prefetched_locate.items():
            if _lbl == target_label or not isinstance(_resp, dict):
                continue
            _bb = _resp.get("bbox") if _resp.get("found") else None
            if _bb and len(_bb) == 4:
                competitor_boxes.append(_normalized_to_pixels(_bb, h_plate, w_plate))

    # Step 3: snap the locate box to a detected blob. This is the PRIMARY path and
    # gives the tightest framing for well-separated teeth, so we keep it, the crop
    # regressions come only from touching/merged teeth, handled below.
    best_blob, snap_dist, snap_conf = _snap_to_blob(
        gemini_xywh, candidates, h_plate, w_plate, snap_tolerance
    )
    overlay = draw_overlay(
        plate,
        candidates,
        target_bbox=best_blob.xywh() if best_blob else None,
    )
    gemini_conf = gemini_resp.get("confidence", "low")

    # Is the snapped blob shared with a neighbour tooth (Otsu-merged touching
    # teeth)? Require BOTH this tooth's box centre AND a neighbour's box centre to
    # fall inside the snapped blob, a strong signal that two teeth really live in
    # one blob. (A looser box-overlap test false-fired on well-separated teeth whose
    # loose locate boxes merely clip the blob's bounding rectangle, needlessly
    # routing clean teeth through the weaker split path.)
    def _center_in_blob(box, blob_box) -> bool:
        cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
        bx, by, bw, bh = blob_box
        return bx <= cx <= bx + bw and by <= cy <= by + bh

    blob_is_merged = False
    if best_blob is not None and competitor_boxes:
        bb = best_blob.xywh()
        if _center_in_blob(gemini_xywh, bb):
            for c in competitor_boxes:
                if _center_in_blob(c, bb):
                    blob_is_merged = True
                    break

    # Clean path: single-tooth blob -> snap + refine (unchanged, best framing)
    if best_blob is not None and not blob_is_merged:
        cropped, tooth_mask, final_bbox, refine_notes, refine_ok = _refine_crop(
            plate, best_blob.xywh(), bg
        )
        if refine_ok:
            _bad, _why = _crop_is_degenerate(cropped, tooth_mask)
            if not _bad:
                if gemini_resp.get("ambiguous"):
                    final_conf = "low"
                elif gemini_conf == "high" and snap_conf == "high":
                    final_conf = "high"
                elif gemini_conf == "low" or snap_conf == "low":
                    final_conf = "low"
                else:
                    final_conf = "medium"
                notes.append(
                    f"Snapped to blob #{best_blob.blob_id} "
                    f"(snap dist = {snap_dist:.3f} × diagonal, snap_conf = {snap_conf})"
                )
                if snap_conf == "low":
                    notes.append(
                        "Low snap confidence — verify this is the correct specimen"
                    )
                notes.extend(refine_notes)
                return CropResult(
                    success=True,
                    cropped=cropped,
                    source_bbox=final_bbox,
                    confidence=final_conf,
                    needs_manual_crop=(final_conf == "low"),
                    flag_reason="Low confidence — please verify crop"
                    if final_conf == "low"
                    else None,
                    overlay_image=overlay,
                    tooth_mask=tooth_mask,
                    condition=None,
                    condition_needs_review=False,
                    notes=notes,
                )
            notes.append(
                f"snap+refine crop degenerate ({_why}) — trying locate-box crop"
            )
        else:
            notes.extend(refine_notes)
            notes.append("snap+refine failed — trying locate-box crop")

    # Split / recovery path: locate-box-anchored crop, with marker-controlled
    # watershed to separate touching teeth. Runs when the blob is merged with a
    # neighbour, or snap/refine failed, NOT for clean teeth (which keep the
    # tighter snap+refine framing above).
    lb_cropped, lb_mask, lb_bbox, lb_notes, lb_ok, lb_split = _crop_by_locate_boxes(
        plate, gemini_xywh, competitor_boxes, bg
    )
    if lb_ok:
        _bad, _why = _crop_is_degenerate(lb_cropped, lb_mask)
        if not _bad:
            overlay = draw_overlay(plate, candidates, target_bbox=lb_bbox)
            notes.extend(lb_notes)
            if gemini_resp.get("ambiguous"):
                final_conf = "low"
            elif lb_split or blob_is_merged:
                final_conf = "medium"  # touching-tooth split, always verify
            elif gemini_conf == "high":
                final_conf = "high"
            elif gemini_conf == "low":
                final_conf = "low"
            else:
                final_conf = "medium"
            if lb_split or blob_is_merged:
                notes.append(
                    "touching-tooth split — verify crop separates the correct specimen"
                )
            return CropResult(
                success=True,
                cropped=lb_cropped,
                source_bbox=lb_bbox,
                confidence=final_conf,
                needs_manual_crop=(final_conf == "low"),
                flag_reason="Low confidence — please verify crop"
                if final_conf == "low"
                else None,
                overlay_image=overlay,
                tooth_mask=lb_mask,
                condition=None,
                condition_needs_review=False,
                notes=notes,
            )
        notes.append(f"locate-box crop degenerate ({_why})")
    notes.extend(lb_notes)

    # Nothing produced a usable crop -> manual
    if best_blob is None:
        notes.append(
            f"Gemini bbox did not align with any detected blob "
            f"(best snap dist = {snap_dist:.2f} × diagonal)"
        )
    return CropResult(
        success=False,
        cropped=None,
        source_bbox=None,
        confidence="needs_manual_crop",
        needs_manual_crop=True,
        flag_reason="No reliable automatic crop — manual crop needed",
        overlay_image=overlay,
        notes=notes,
    )


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Crop a tooth sub-figure from a plate image."
    )
    parser.add_argument("plate", help="Path to the plate image")
    parser.add_argument(
        "--label", required=True, help="Target sub-figure label (e.g. '2a')"
    )
    parser.add_argument("--caption", default="", help="Caption text from the paper")
    parser.add_argument(
        "--auto-crop",
        action="store_true",
        help="Enable automatic blob detection + Gemini localization",
    )
    parser.add_argument(
        "--manual-bbox",
        metavar="X,Y,W,H",
        help="Manual crop box in plate pixel coordinates (requires auto-crop off)",
    )
    parser.add_argument("--output", help="Save crop image to this path")
    parser.add_argument("--overlay", help="Save overlay image to this path")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rpm", type=float, default=10.0)
    args = parser.parse_args()

    manual_bbox = None
    if args.manual_bbox:
        parts = [int(v) for v in args.manual_bbox.split(",")]
        manual_bbox = (parts[0], parts[1], parts[2], parts[3])

    client: GeminiClient | None = None
    if args.auto_crop:
        client = GeminiClient(dry_run=args.dry_run, rpm_limit=args.rpm)

    result = crop_tooth_from_plate(
        args.plate,
        target_label=args.label,
        caption_text=args.caption,
        client=client,
        auto_crop=args.auto_crop,
        manual_bbox=manual_bbox,
    )

    print(f"\nSuccess           : {result.success}")
    print(f"Confidence        : {result.confidence}")
    print(f"Needs manual crop : {result.needs_manual_crop}")
    if result.source_bbox:
        print(
            f"Source bbox       : x={result.source_bbox[0]} y={result.source_bbox[1]} "
            f"w={result.source_bbox[2]} h={result.source_bbox[3]}"
        )
    if result.flag_reason:
        print(f"Flag reason       : {result.flag_reason}")
    if result.condition:
        print(
            f"Condition         : {result.condition} "
            f"(needs_review={result.condition_needs_review})"
        )
    for n in result.notes:
        if n:
            print(f"  • {n}")

    if result.cropped is not None and args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, result.cropped)
        print(f"\nCrop saved    → {args.output}")

    if result.overlay_image is not None and args.overlay:
        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.overlay, result.overlay_image)
        print(f"Overlay saved → {args.overlay}")
    elif result.overlay_image is None and args.auto_crop:
        print("\n(No overlay — detection failed before candidate stage)")
