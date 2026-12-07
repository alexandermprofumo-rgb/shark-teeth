"""Turns a paper PDF into draft review rows, with OCR for scanned papers, one Gemini
call per caption, cropping and outline extraction.

Pipeline
--------
1. Open PDF; detect scanned (no text layer) → OCR with pytesseract.
   If tesseract finds no captions, escalate one page at a time to Gemini Flash-Lite.
2. Extract captions (Fig./Plate labels + text) from the recovered text.
3. For each caption:
   a. Collect candidate figure images from the same and adjacent pages.
   b. ONE Gemini Flash-Lite call per caption that simultaneously:
      - Pairs the caption to the correct image (label-driven, not spatial).
      - Detects whether it shows shark teeth.
      - Identifies view (labial/lingual/…) and drawing-vs-photo.
      - Rates quality (completeness, contrast).
      Results are cached by SHA-256(image bytes + caption label), reruns are free.
   c. Non-tooth figures are skipped (logged). Line-drawing-only teeth are
      accepted but flagged needs_supervisor.
4. For each accepted tooth figure:
   - Run metadata_extractor.extract_from_caption → list[ReviewRow].
   - Run plate_cropper.crop_tooth_from_plate → CropResult.
   - Run image_processing.process_image → orientation proposal.
   - Annotate all meta_* image/crop/orientation fields on each row.
5. Write each caption's rows to the queue immediately (checkpoint behaviour).
   A mid-paper crash resumes from the next unprocessed caption.

Quota guardrails
----------------
- Flash-Lite for classification/pairing (cheap).
- Flash for metadata extraction (already in metadata_extractor).
- Vision results cached in SQLite (VisionCache), never re-spend quota on the
  same image.
- Exponential backoff lives in GeminiClient; daily-cap RuntimeError is caught
  here, progress saved, and a CheckpointError is raised so callers can schedule
  a retry.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import pymupdf as fitz

from shark_teeth.gemini_client import GeminiClient, FLASH_LITE
from shark_teeth.metadata_extractor import find_captions, extract_from_caption
from shark_teeth.plate_cropper import (
    crop_tooth_from_plate,
    prefetch_plate_locations,
    _normalized_to_pixels,
)
from shark_teeth.image_processing import load_image
from shark_teeth.review_queue import ReviewQueue
from shark_teeth.schema import ReviewRow
from shark_teeth.vision_cache import VisionCache, compound_hash

if TYPE_CHECKING:
    from shark_teeth.occurrence_matcher import OccurrenceMatcher

log = logging.getLogger(__name__)

# Images with pixel area above this are treated as full-page background scans.
# Set high enough to keep real high-resolution plate scans, such as those in
# Sokolskyi & Guinot 2021 (5.3M), Thies 1981 (4.7M) and Halter 1995 (8.7M).
_FULLPAGE_AREA = 15_000_000
# Images below this are decorations / noise
_MIN_AREA = 10_000
# Minimum chars across sampled pages to count as a text PDF
_SCAN_CHAR_THRESHOLD = 100


# Result type


@dataclass
class IngestResult:
    rows: list[ReviewRow]
    n_skipped: int = 0
    n_supervisor: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    stats: dict = field(default_factory=dict)


class CheckpointError(RuntimeError):
    """Raised when the daily Gemini quota is exhausted mid-paper.
    Progress has been saved; re-run to continue from the last checkpoint."""


# Step 1: Scanned PDF detection and OCR


def detect_scanned(doc: fitz.Document, sample_pages: int = 3) -> bool:
    """Return True if the PDF has no extractable text (likely scanned images)."""
    pages = min(sample_pages, len(doc))
    total = sum(len(doc[i].get_text().strip()) for i in range(pages))
    return total < _SCAN_CHAR_THRESHOLD


def _tesseract_page(page: fitz.Page) -> str:
    """Render a page to a bitmap and OCR with pytesseract."""
    try:
        import pytesseract
        from PIL import Image
        import io
    except ImportError as exc:
        raise ImportError(
            "pytesseract and Pillow are required for scanned PDFs.\n"
            "  pip install pytesseract pillow\n"
            "  brew install tesseract"
        ) from exc

    mat = fitz.Matrix(300 / 72, 300 / 72)  # 300 dpi
    pix = page.get_pixmap(matrix=mat)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def _gemini_ocr_page(page: fitz.Page, client: GeminiClient) -> str:
    """Fallback: render page and ask Flash-Lite to extract the text."""
    mat = fitz.Matrix(2.0, 2.0)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("jpeg")
    return client.generate_with_images(
        "Extract all text from this scientific paper page verbatim, "
        "including all figure captions exactly as written.",
        [(img_bytes, "image/jpeg")],
        model=FLASH_LITE,
    )


def _extract_text(doc: fitz.Document, client: GeminiClient | None) -> str:
    """
    Extract full paper text. For scanned PDFs, OCR each page with tesseract
    and fall back to Gemini Flash-Lite when tesseract yields no captions on a page.
    """
    pages_text: list[str] = []
    for page in doc:
        native = page.get_text().strip()
        if native:
            pages_text.append(native)
            continue
        # Scanned page, try tesseract first
        try:
            ocr_text = _tesseract_page(page)
        except ImportError:
            ocr_text = ""
        if ocr_text.strip():
            pages_text.append(ocr_text)
        elif client is not None:
            log.debug("Page %d: tesseract empty, escalating to Gemini", page.number + 1)
            pages_text.append(_gemini_ocr_page(page, client))
    return "\n".join(pages_text)


def _extract_text_and_captions_via_ocr(
    doc: fitz.Document,
    client: GeminiClient | None,
    force_ocr: bool = False,
) -> tuple[str, list[dict]]:
    """
    OCR pages and find captions with their true page numbers.

    Used for (a) genuinely scanned PDFs (no text layer), pages with usable
    native text are kept as-is, only blank pages are OCR'd, and (b), with
    force_ocr=True, PDFs whose embedded text layer decodes to garbage because
    of a broken font/ToUnicode CMap (seen in Thies 1981, where "Thies"
    extracts as "Tnrns"): native text is unusable for caption regex matching
    there, so every page is rendered to a bitmap and OCR'd regardless.
    """
    pages_text: list[str] = []
    all_captions: list[dict] = []
    for page in doc:
        native = "" if force_ocr else page.get_text().strip()
        if native:
            page_text = native
        else:
            try:
                page_text = _tesseract_page(page)
            except ImportError:
                page_text = ""
            if not page_text.strip() and client is not None:
                page_text = _gemini_ocr_page(page, client)
        pages_text.append(page_text)

        page_num = page.number + 1  # 1-based
        page_captions_before = len(all_captions)
        for line in page_text.splitlines():
            line = line.strip()
            if not _CAP_START_RE.match(line) or len(line) < 30:
                continue
            m = _CAP_LABEL_RE.match(line)
            label = m.group(1).strip() if m else line[:20]
            all_captions.append(
                {
                    "index": len(all_captions),
                    "label": label,
                    "text": line,
                    "page": page_num,
                }
            )

        # Inline-caption fallback: when no block-start captions were found on this
        # page, scan for figure references embedded mid-paragraph (e.g. Thies 1981
        # "Holotypus: ... Abb. 1a, b; Lokalität 2...").  The whole sentence is kept
        # as the caption text so the classifier has enough context.
        if len(all_captions) == page_captions_before:
            seen_inline: set[str] = set()
            for line in page_text.splitlines():
                line = line.strip()
                if len(line) < 20:
                    continue
                for m in _INLINE_FIG_RE.finditer(line):
                    label = m.group(1).strip()
                    # Deduplicate: same label on same page should appear at most once.
                    dedup_key = f"{page_num}:{label.lower()}"
                    if dedup_key in seen_inline:
                        continue
                    seen_inline.add(dedup_key)
                    all_captions.append(
                        {
                            "index": len(all_captions),
                            "label": label,
                            "text": line,
                            "page": page_num,
                        }
                    )

    return "\n".join(pages_text), all_captions


# Step 2: Figure image extraction per page


def extract_page_images(
    doc: fitz.Document,
    page_num: int,  # 1-based
    output_dir: Path,
) -> list[dict]:
    """
    Extract candidate figure images from one page.

    Returns list of dicts: {path, xref, width, height, bytes, mime}.
    Full-page background scans and tiny icons are filtered out.
    Multi-panel plates are kept whole, plate_cropper handles panel isolation.
    """
    page = doc[page_num - 1]
    output_dir.mkdir(parents=True, exist_ok=True)
    seen: set[int] = set()
    results: list[dict] = []

    for img_info in page.get_images(full=True):
        xref = img_info[0]
        if xref in seen:
            continue
        seen.add(xref)

        raw = doc.extract_image(xref)
        w, h = raw["width"], raw["height"]
        area = w * h

        if area >= _FULLPAGE_AREA:
            log.debug(
                "Page %d xref=%d: skipping full-page scan (%dx%d)", page_num, xref, w, h
            )
            continue
        if area < _MIN_AREA:
            continue

        ext = raw["ext"]
        fname = f"page{page_num:03d}_xref{xref}.{ext}"
        fpath = output_dir / fname
        fpath.write_bytes(raw["image"])

        results.append(
            {
                "path": str(fpath),
                "xref": xref,
                "page": page_num,
                "width": w,
                "height": h,
                "bytes": raw["image"],
                "mime": "image/png" if ext.lower() == "png" else "image/jpeg",
            }
        )
    return results


# Step 3: Integrated classify-and-pair Gemini call

_CP_SYSTEM = (
    "You are a paleontology research assistant evaluating scientific paper figures. "
    "Return ONLY valid JSON, no prose."
)

# Bump this string to invalidate all cached classify_and_pair results.
_CP_VERSION = "v5"

_CP_PROMPT = """\
You are given {n} image(s) from page {page} of a scientific paper and one figure caption.
Answer ALL of the following in ONE JSON response:

1. PAIRING — which image (1-indexed) corresponds to the figure label "{label}"?
   Return null if none of the images matches.
2. TOOTH CHECK — does the paired image show shark teeth or other chondrichthyan teeth?
   Include: photographs, SEM images, light-microscope images, line drawings, engravings,
   black-and-white illustrations, and photographic plates of individual teeth, tooth rows,
   or plates of multiple tooth specimens. Also include any image where a figure caption
   mentions specimen numbers, tooth positions, or species names of sharks or rays.
   Exclude ONLY: maps, graphs, histograms, stratigraphic columns, cladograms, phylogenies,
   whole-body reconstructions, and photographs of entire animals with no teeth visible.
   IMPORTANT: default to is_tooth=true when uncertain — false positives are reviewed and
   rejected by a human, but missed teeth cannot be recovered. Prefer recall over precision.
3. SUB-PANELS — list every labelled sub-panel in the paired image (e.g. 4A, 4B, 4C …)
   with anatomical view, a tight bounding box, and cusp direction.
   View values: "labial" | "lingual" | "anterior" | "posterior" | "occlusal" | "basal" | "unclear"
   Bbox: [ymin, xmin, ymax, xmax] integers 0-1000 (normalised: 0=top/left, 1000=bottom/right).
   cusp_right: for labial/lingual views only — does the main cusp point toward the RIGHT side of the
     image? (true = cusp leans right, false = cusp leans left, null = not applicable or unclear)
   If the whole image is a single unlabelled tooth, use label="{label}", view="unclear",
   bbox=[0, 0, 1000, 1000].
4. DRAWING TYPE — is this a LINE DRAWING or SKETCH (true) rather than a photograph or SEM (false)?
5. QUALITY — image contrast only ("high"/"medium"/"low").

Caption:
{caption}

Return exactly this JSON (no prose, no extra keys):
{{
  "paired_index": 1,
  "is_tooth": true,
  "sub_panels": [
    {{"label": "4A", "view": "labial",  "bbox": [0,   0, 500, 300], "cusp_right": false}},
    {{"label": "4B", "view": "lingual", "bbox": [500, 0, 1000, 300], "cusp_right": false}}
  ],
  "drawing_only": false,
  "contrast": "high",
  "suitable": true,
  "confidence": "high",
  "notes": "one sentence"
}}
"""

# View priority for best-view selection (lower = better for EFD shape analysis)
_VIEW_PRIORITY: dict[str, int] = {
    "labial": 0,
    "lingual": 1,
    "anterior": 2,
    "posterior": 3,
    "basal": 4,
    "occlusal": 5,
    "unclear": 6,
    "multiple": 7,
}


def _figure_number(cap_label: str) -> str:
    """Extract the figure number from a caption label ('Fig. 8' -> '8',
    'Plate 2, fig 3' -> '2', 'Abb. 1-4' -> '1'). Empty string if none."""
    m = re.search(r"\d+", cap_label or "")
    return m.group(0) if m else ""


def _qualify_figure(figure_str: str, cap_label: str) -> str:
    """Prefix the caption's figure number onto bare panel labels so every row
    carries its figure NUMBER, the provenance a human needs to spot/correct a
    wrong-figure crop. 'A' under 'Fig. 8' -> '8A'; a label that already begins
    with a digit (e.g. Müller's '2a', already figure-numbered) is left unchanged.
    Handles comma-separated multi-view labels ('A, B' -> '8A, 8B')."""
    fignum = _figure_number(cap_label)
    if not figure_str or not fignum:
        return figure_str
    out = []
    for tok in [t.strip() for t in figure_str.split(",") if t.strip()]:
        if tok[0].isdigit():
            out.append(tok)  # already figure-numbered
        else:
            out.append(f"{fignum}{tok}")  # bare letter -> prefix figure number
    return ", ".join(out) if out else figure_str


def classify_and_pair(
    page_images: list[dict],
    caption: dict,
    client: GeminiClient,
    cache: VisionCache,
) -> dict:
    """
    One Flash-Lite call that pairs a caption to its plate image AND classifies
    it (tooth/non-tooth, view, line-drawing, quality) all at once.

    Results are cached by SHA-256(sorted image bytes + caption label bytes).
    """
    _DEFAULTS = {
        "paired_index": None,
        "is_tooth": False,
        "sub_panels": [],
        "drawing_only": False,
        "contrast": "unknown",
        "suitable": False,
        "confidence": "low",
        "notes": "",
    }

    if not page_images:
        return _DEFAULTS

    label = caption.get("label", "")
    cap_text = caption.get("text", "")
    page = caption.get("page", 0)

    # Deterministic cache key: sorted image bytes + caption label + prompt version
    img_parts = [img["bytes"] for img in sorted(page_images, key=lambda x: x["xref"])]
    content_hash = compound_hash(*img_parts, label.encode(), _CP_VERSION.encode())

    cached = cache.get(content_hash, "classify_pair")
    if cached is not None:
        log.debug("Cache hit for classify_pair (label=%s)", label)
        return {**_DEFAULTS, **cached}

    prompt = _CP_PROMPT.format(
        n=len(page_images),
        page=page,
        label=label,
        caption=cap_text[:600],
    )
    images_arg = [(img["bytes"], img["mime"]) for img in page_images]

    try:
        raw = client.generate_json_with_images(
            prompt, images_arg, model=FLASH_LITE, system_instruction=_CP_SYSTEM
        )
    except RuntimeError as exc:
        raise CheckpointError(
            "Gemini quota exhausted during classify_and_pair"
        ) from exc

    if not isinstance(raw, dict):
        log.warning("classify_and_pair: unexpected response type %s", type(raw))
        return _DEFAULTS

    result = {**_DEFAULTS, **raw}
    cache.put(content_hash, "classify_pair", result)
    return result


def _best_sub_panel(
    figure_str: str,
    sub_panel_map: dict[str, dict],
) -> tuple[str | None, str, list | None, bool | None]:
    """
    Given a figure field like "4A, 4B, 4C, 4D" and a {label: {"view","bbox","cusp_right"}} map
    from classify_and_pair, return (best_label, best_view, best_bbox_or_None, cusp_right_or_None).
    Bbox is [ymin, xmin, ymax, xmax] in normalised 0-1000 coords.
    cusp_right is the visual cusp-direction flag from the labial/lingual panel (True = cusp -> right).
    Falls back to the first label with view "unclear" when nothing is mapped.
    """
    labels = [t.strip() for t in figure_str.replace(",", " ").split() if t.strip()]
    best_label: str | None = None
    best_view = "unclear"
    best_bbox: list | None = None
    best_cusp_right: bool | None = None
    best_priority = 999
    for lbl in labels:
        # Exact match first; then try stripping numeric prefix ("2A" -> "A", "13B" -> "B")
        entry = sub_panel_map.get(lbl) or {}
        if not entry:
            stripped = lbl.lstrip("0123456789")
            if stripped and stripped != lbl:
                entry = sub_panel_map.get(stripped) or {}
        view = entry.get("view", "unclear")
        pri = _VIEW_PRIORITY.get(view, 6)
        if pri < best_priority:
            best_label = lbl
            best_view = view
            best_bbox = entry.get("bbox")
            best_cusp_right = entry.get("cusp_right")
            best_priority = pri
    if best_label is None and labels:
        lbl0 = labels[0]
        entry = sub_panel_map.get(lbl0) or {}
        if not entry:
            stripped = lbl0.lstrip("0123456789")
            if stripped and stripped != lbl0:
                entry = sub_panel_map.get(stripped) or {}
        best_label = lbl0
        best_bbox = entry.get("bbox")
        best_cusp_right = entry.get("cusp_right")
    return best_label, best_view, best_bbox, best_cusp_right


# Step 4a: Crop and orient one tooth


def _crop_and_orient(
    plate_info: dict,
    target_label: str,
    caption_text: str,
    client: GeminiClient,
    crops_dir: Path,
    tooth_id: int,
    cache: VisionCache | None = None,
    prefetched_locate: dict | None = None,
) -> dict:
    """Run crop_tooth_from_plate + process_image. Return a dict of meta_* fields."""
    plate_bytes = plate_info["bytes"]

    crop_result = crop_tooth_from_plate(
        plate_source=plate_bytes,
        target_label=target_label,
        caption_text=caption_text,
        client=client,
        auto_crop=True,
        cache=cache,
        prefetched_locate=prefetched_locate,
    )

    crop_path: str | None = None
    overlay_path: str | None = None

    if crop_result.success and crop_result.cropped is not None:
        crop_path = str(crops_dir / f"{tooth_id}_crop.jpg")
        cv2.imwrite(crop_path, crop_result.cropped)
        if crop_result.overlay_image is not None:
            overlay_path = str(crops_dir / f"{tooth_id}_overlay.jpg")
            cv2.imwrite(overlay_path, crop_result.overlay_image)
        # Save the clean binary tooth mask from _refine_crop as a lossless PNG
        # sibling. EFD/outline extraction should prefer this over re-thresholding
        # the lossy color JPEG, the mask is the pipeline's actual segmentation,
        # not a naive Otsu re-derivation of a shaded photograph.
        if crop_result.tooth_mask is not None:
            mask_path = str(crops_dir / f"{tooth_id}_mask.png")
            cv2.imwrite(mask_path, crop_result.tooth_mask)

    bbox_str: str | None = None
    if crop_result.source_bbox:
        bbox_str = "{},{},{},{}".format(*crop_result.source_bbox)

    # Orientation
    rotation: float | None = None
    mirror = False
    needs_sup_orientation = False
    orientation_reason: list[str] = []

    if crop_result.success and crop_result.cropped is not None:
        rotation = 0.0  # rotation is fully manual; auto-rotation disabled

    needs_sup_crop = crop_result.needs_manual_crop or not crop_result.success
    if needs_sup_crop:
        orientation_reason.append(crop_result.flag_reason or "auto-crop failed")

    return {
        "meta_crop_path": crop_path,
        "meta_overlay_path": overlay_path,
        "meta_crop_bbox": bbox_str,
        "meta_crop_confidence": crop_result.confidence,
        "meta_crop_needs_manual": crop_result.needs_manual_crop,
        "meta_proposed_rotation_deg": rotation,
        "meta_proposed_mirror": mirror,
        "meta_condition": crop_result.condition,
        "meta_condition_needs_review": crop_result.condition_needs_review,
        "_needs_sup_crop": needs_sup_crop,
        "_orientation_reason": orientation_reason,
        "_needs_sup_orientation": needs_sup_orientation,
    }


# Step 4b: Per-specimen metadata from paper text

_ST_SYSTEM = "You are a paleontology data extractor. Return ONLY valid JSON, no prose."

_ST_PROMPT = """\
Below is the text of a scientific paper followed by a list of tooth specimens.
For EACH specimen, search the paper text for: jaw position (upper/lower),
side (left/right), sex (male/female), body length (numeric, mm), and length type
(TL/SL/FL/BL/etc.). Only fill fields that are EXPLICITLY stated. Leave blank if absent.

Specimens:
{specimens_json}

Paper text (first 5000 chars):
{paper_text}

Return a JSON array — one object per tooth_id:
[
  {{
    "tooth_id": 866,
    "jaw": "upper",
    "side": "right",
    "sex": "",
    "body_length": null,
    "length_type": ""
  }}
]
Include all tooth_ids even when all fields are blank.
"""


def extract_specimen_table(
    full_text: str,
    rows: list[ReviewRow],
    client: GeminiClient,
    cache: VisionCache,
) -> dict[int, dict]:
    """
    Single Flash text call per paper: fill jaw/side/sex/body_length/length_type
    from the paper narrative for every non-excluded row.

    Returns {tooth_id -> {jaw, side, sex, body_length, length_type}}.
    Results are cached by SHA-256(paper_text[:2000] + all tooth_ids).
    """
    non_excl = [r for r in rows if not r.meta_excluded]
    if not non_excl:
        return {}

    specimens = [
        {
            "tooth_id": r.Tooth_ID,
            "specimen_id": r.Specimen or "",
            "species": r.Species or "",
        }
        for r in non_excl
    ]

    import json as _json

    specimens_json = _json.dumps(specimens, indent=2)

    # Cache key: first 2000 chars of text + all tooth_ids in order
    id_bytes = ",".join(str(r.Tooth_ID) for r in non_excl).encode()
    content_hash = compound_hash(full_text[:2000].encode(), id_bytes)
    cached = cache.get(content_hash, "specimen_table")
    if cached is not None:
        log.debug("Cache hit for specimen_table (%d rows)", len(non_excl))
        return {
            int(item["tooth_id"]): item for item in cached if isinstance(item, dict)
        }

    prompt = _ST_PROMPT.format(
        specimens_json=specimens_json,
        paper_text=full_text[:5000],
    )
    try:
        raw = client.generate_json(
            prompt, model=FLASH_LITE, system_instruction=_ST_SYSTEM
        )
    except RuntimeError:
        log.warning("extract_specimen_table: quota hit, skipping")
        return {}

    if not isinstance(raw, list):
        log.warning("extract_specimen_table: unexpected response type %s", type(raw))
        return {}

    cache.put(content_hash, "specimen_table", raw)
    return {
        int(item["tooth_id"]): item
        for item in raw
        if isinstance(item, dict) and "tooth_id" in item
    }


# View-duplicate merging


def _boxes_pairwise_distinct(boxes: list, min_iou_sep: float = 0.6) -> bool:
    """True if no two (x,y,w,h) boxes overlap by more than min_iou_sep IoU, i.e.
    the per-label locate boxes point at genuinely different regions, so splitting
    a blob collision into per-box crops is safe."""

    def _iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 1.0

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _iou(boxes[i], boxes[j]) > min_iou_sep:
                return False
    return True


def _merge_view_duplicates(rows: list[ReviewRow]) -> list[ReviewRow]:
    """
    Merge rows that are different views of the same physical tooth.

    Groups by (Specimen, Species, Number, Figure-panel) when Specimen is non-empty,
    else by (Species, Jaw, Side, Number, Position).  For each group, the Figure fields
    are concatenated so that _best_sub_panel can later choose the single best view.
    The row with the earliest Tooth_ID is kept as the canonical row.

    ASSOCIATED-SET SAFETY: an "associated tooth set"/"dentition" figure gives ONE
    shared catalogue number for SEVERAL distinct teeth (e.g. FHSM VP-13961, panels
    A–E = five different teeth). Keying on Specimen+Species alone collapsed all of
    them into one row, silently dropping four real teeth. The extractor already
    emits one object per physical tooth (single-letter Figure) vs. one object per
    tooth-with-many-views (multi-letter Figure like "A, B, C"), so we include the
    normalised Figure panel in the key: distinct single panels stay distinct, while
    a genuine one-tooth-many-views object is a single row and is untouched. A true
    extraction duplicate (same Specimen AND same Figure) still merges.
    """
    from collections import OrderedDict

    def _fig_key(fig: str) -> str:
        """Order-independent panel signature: 'B, A' == 'A, B'."""
        toks = [t.strip() for t in (fig or "").replace(",", " ").split() if t.strip()]
        return ",".join(sorted(toks))

    groups: OrderedDict[tuple, list[ReviewRow]] = OrderedDict()
    _singleton_idx = 0
    for row in rows:
        spec = (row.Specimen or "").strip()
        jaw = (row.Jaw or "").strip()
        side = (row.Side or "").strip()
        number = (row.Number or "").strip()
        position = (row.Position or "").strip()
        if spec:
            key = (
                "spec",
                spec,
                (row.Species or "").strip(),
                number,
                _fig_key(row.Figure),
            )
        elif jaw or side or number or position:
            key = ("attr", (row.Species or "").strip(), jaw, side, number, position)
        else:
            # No Specimen and no distinguishing attributes, not enough
            # evidence to treat as the same physical tooth as another row
            # (e.g. distinct specimens in different sub-panels of a plate
            # that the source doesn't separately number). Never merge.
            key = ("unique", _singleton_idx)
            _singleton_idx += 1
        groups.setdefault(key, []).append(row)

    merged: list[ReviewRow] = []
    for grp in groups.values():
        if len(grp) == 1:
            merged.append(grp[0])
            continue
        # Combine all Figure labels; deduplicate while preserving order.
        all_labels: list[str] = []
        seen_labels: set[str] = set()
        for r in grp:
            for lbl in (r.Figure or "").replace(",", " ").split():
                lbl = lbl.strip()
                if lbl and lbl not in seen_labels:
                    all_labels.append(lbl)
                    seen_labels.add(lbl)
        canonical = grp[0]
        canonical.Figure = ", ".join(all_labels) if all_labels else canonical.Figure
        merged.append(canonical)

    # Second pass: drop rows where the same Specimen appears more than once with the
    # same Figure label (extraction artifact, one specimen listed under multiple species).
    # Keep only the first occurrence; drop subsequent duplicates silently.
    seen_spec_fig: set[tuple] = set()
    deduped: list[ReviewRow] = []
    for r in merged:
        spec = (r.Specimen or "").strip()
        if spec:
            key = (spec, (r.Figure or "").strip())
            if key in seen_spec_fig:
                log.debug(
                    "Dropping duplicate: Specimen=%s Figure=%s Species=%s",
                    r.Specimen,
                    r.Figure,
                    r.Species,
                )
                continue
            seen_spec_fig.add(key)
        deduped.append(r)
    return deduped


# Main entry point


def ingest_paper(
    pdf_path: Path | str,
    queue: ReviewQueue,
    client: GeminiClient,
    output_dir: Path | str,
    occ_matcher: OccurrenceMatcher | None = None,
    cache: VisionCache | None = None,
    _doc: fitz.Document | None = None,  # injected in tests
    paper_hash: str | None = None,  # threaded from worker for DB ownership
) -> IngestResult:
    """
    Full front-door pipeline: one PDF -> draft ReviewRows in the queue.

    Parameters
    ----------
    pdf_path:    Local path to the paper PDF.
    queue:       ReviewQueue to write draft rows into.
    client:      GeminiClient (Flash for extraction, Flash-Lite for classify/pair).
    output_dir:  Root directory for per-paper images. Subdirs figures/ and crops/
                 are created automatically.
    occ_matcher: Optional OccurrenceMatcher; if provided, ranks PBDB candidates
                 and stores the top match in Notes for the reviewer.
    cache:       VisionCache; defaults to output_dir.parent/vision_cache.db.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    crops_dir = output_dir / "crops"
    figures_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    if cache is None:
        cache = VisionCache(output_dir.parent / "vision_cache.db")

    doc = _doc or fitz.open(pdf_path)
    _t_paper_start = time.monotonic()
    _stats: dict = {"locate_calls": 0, "batch_hits": 0, "fallbacks": 0, "captions": 0}
    log.info("Ingesting %s (%d pages)", pdf_path.name, len(doc))

    # Text extraction
    scanned = detect_scanned(doc)
    if scanned:
        log.info("Scanned PDF detected — OCR enabled")
        full_text, captions = _extract_text_and_captions_via_ocr(doc, client)
    else:
        full_text = _extract_text(doc, None)
        captions = find_captions(doc)

    # Caption detection
    if not full_text.strip():
        return IngestResult(rows=[], errors=["No text extracted from PDF"])

    if not captions and not scanned:
        # Native text layer may decode to garbage from a broken font/ToUnicode
        # CMap (seen in Thies 1981), fall back to OCR before giving up.
        log.info("No captions in native text for %s — retrying via OCR", pdf_path.name)
        ocr_text, ocr_captions = _extract_text_and_captions_via_ocr(
            doc, client, force_ocr=True
        )
        if ocr_captions:
            full_text, captions = ocr_text, ocr_captions

    if not captions:
        log.warning("No figure captions found in %s", pdf_path.name)
        return IngestResult(rows=[], errors=["No figure captions found"])

    # Progress source
    # A caption is "done" iff the QUEUE already holds rows for it, the single
    # source of truth. The old signal (vision-cache ingest_progress) lived in a
    # separate DB, so a queue rebuild/reset left captions marked done with no
    # rows behind them, and re-ingest skipped them -> permanent silent data-loss.
    # Fall back to the cache only for the CSV-based ReviewQueue, which has no
    # queue-derived progress query.
    _use_queue_progress = hasattr(queue, "present_caption_indices")
    _present_caps: set[int] = (
        queue.present_caption_indices(str(pdf_path)) if _use_queue_progress else set()
    )

    def _caption_done(idx: int) -> bool:
        if _use_queue_progress:
            return idx in _present_caps
        return cache.is_caption_done(str(pdf_path), idx)

    # Already-complete guard
    all_done = all(_caption_done(c["index"]) for c in captions)
    if all_done:
        log.info(
            "All %d captions already processed for %s — skipping",
            len(captions),
            pdf_path.name,
        )
        return IngestResult(rows=[], errors=[])

    log.info("Found %d captions", len(captions))

    all_rows: list[ReviewRow] = []
    n_skipped = 0
    n_supervisor = 0
    errors: list[str] = []

    for cap in captions:
        cap_idx = cap["index"]
        cap_label = cap["label"]

        if _caption_done(cap_idx):
            log.debug("Caption %d already processed, skipping", cap_idx)
            continue

        page_num = cap["page"]
        page_images: list[dict] = []
        for pn in range(max(1, page_num - 1), min(len(doc), page_num + 1) + 1):
            page_images.extend(extract_page_images(doc, pn, figures_dir))

        if not page_images:
            # Fallback: caption page has no nearby images, happens when
            # captions are embedded in body text far from the plate pages
            # (Thies 1981) or when OCR page numbers don't line up exactly.
            # Search the whole document, closest pages first, capped to
            # keep the Gemini pairing call cheap.
            all_imgs: list[dict] = []
            for pn in range(1, len(doc) + 1):
                all_imgs.extend(extract_page_images(doc, pn, figures_dir))
            all_imgs.sort(key=lambda d: abs(d["page"] - page_num))
            page_images = all_imgs[:10]
            if page_images:
                log.debug(
                    "Caption '%s': no images near page %d; using %d from whole document",
                    cap_label,
                    page_num,
                    len(page_images),
                )

        if not page_images:
            log.warning("No figures near page %d for caption '%s'", page_num, cap_label)
            n_skipped += 1
            cache.mark_caption_done(str(pdf_path), cap_idx, [])
            continue

        # Classify + pair
        try:
            cls = classify_and_pair(page_images, cap, client, cache)
        except CheckpointError as exc:
            errors.append(str(exc))
            log.error("Quota exhausted at caption %d — saved progress", cap_idx)
            raise

        if not cls.get("is_tooth", False):
            log.info("Caption '%s' classified as non-tooth, skipping", cap_label)
            n_skipped += 1
            cache.mark_caption_done(str(pdf_path), cap_idx, [])
            continue

        paired_idx = cls.get("paired_index")
        if paired_idx is None or not (1 <= int(paired_idx) <= len(page_images)):
            log.warning("No matching figure for caption '%s'", cap_label)
            n_skipped += 1
            cache.mark_caption_done(str(pdf_path), cap_idx, [])
            continue

        plate_info = page_images[int(paired_idx) - 1]
        drawing_only = bool(cls.get("drawing_only", False))
        not_suitable = not bool(cls.get("suitable", True))

        # Build sub-panel lookup: {label -> {"view": str, "bbox": list|None, "cusp_right": bool|None}}
        sub_panels = cls.get("sub_panels") or []
        sub_panel_map: dict[str, dict] = {
            p["label"]: {
                "view": p.get("view", "unclear"),
                "bbox": p.get("bbox"),
                "cusp_right": p.get(
                    "cusp_right"
                ),  # bool|None, set only for labial/lingual
            }
            for p in sub_panels
            if isinstance(p, dict) and p.get("label")
        }
        # Fallback: when Gemini returned an overall view but no sub-panel breakdown,
        # treat every panel in this figure as having that view.
        fallback_view = cls.get("view") or "unclear"

        # Metadata extraction
        first_id = queue.next_id()
        try:
            meta_rows = extract_from_caption(
                caption=cap["text"],
                paper_text=full_text,
                first_tooth_id=first_id,
                source_pdf=str(pdf_path),
                client=client,
                cache=cache,
            )
        except RuntimeError as exc:
            errors.append(f"Quota exhausted extracting caption '{cap_label}'")
            raise CheckpointError(str(exc)) from exc

        # Deduplicate: if the LLM still returned one row per view, merge them.
        # Two rows are the same physical tooth when they share (Specimen, Species, Number)
        # or, when Specimen is blank, (Species, Jaw, Side, Number, Position).
        meta_rows = _merge_view_duplicates(meta_rows)

        # Summary/range-chart guard: a stratigraphic-occurrence or faunal-range figure
        # lists many species with NO catalogue numbers. The extractor turns that list
        # into one specimen-less row per species. But some genuine tooth plates also
        # print no catalogue numbers (e.g. "Fig. 5. Additional euselachian teeth ...,
        # labial views"), so "≥3 specimen-less rows" alone over-excludes real teeth.
        # Only EXCLUDE when the caption also reads like a chart: stratigraphic/range
        # vocabulary AND no anatomical-view terms (real tooth plates name the view).
        # Otherwise keep the rows but flag them for a supervisor to confirm they are
        # figured teeth rather than silently dropping them.
        _CHART_VOCAB = re.compile(
            r"\b(range|ranges|stratigraph\w*|biostratigraph\w*|occurrence\w*|"
            r"biozone\w*|\bzone\b|distribution|abundance|correlation|"
            r"chronostrat\w*|\bMa\b|\bage\b|column|log\b)",
            re.IGNORECASE,
        )
        _VIEW_VOCAB = re.compile(
            r"\b(labial|lingual|occlusal|anterior|posterior|mesial|distal|"
            r"basal|apical|profile|crown|root|cusp)\w*",
            re.IGNORECASE,
        )
        _nonexcl_mr = [r for r in meta_rows if not r.meta_excluded]
        if len(_nonexcl_mr) >= 3 and all(
            not (r.Specimen or "").strip() for r in _nonexcl_mr
        ):
            _cap_txt = cap.get("text") or ""
            _looks_chart = bool(
                _CHART_VOCAB.search(_cap_txt)
            ) and not _VIEW_VOCAB.search(_cap_txt)
            if _looks_chart:
                for r in meta_rows:
                    if not r.meta_excluded:
                        r.meta_excluded = True
                        r.meta_exclusion_reason = (
                            "no specimen numbers across the whole figure AND caption "
                            "reads as a stratigraphic/range-chart or summary figure, "
                            "not individual teeth"
                        )
                log.info(
                    "Caption '%s': %d specimen-less rows excluded as summary/chart figure",
                    cap_label,
                    len(_nonexcl_mr),
                )
            else:
                for r in meta_rows:
                    if not r.meta_excluded:
                        r.meta_needs_supervisor = True
                        _prior = (r.meta_supervisor_reason or "").strip()
                        _note = (
                            "figure has no catalogue numbers — confirm these are "
                            "figured teeth, not a range/summary chart"
                        )
                        r.meta_supervisor_reason = (
                            f"{_prior}; {_note}" if _prior else _note
                        )
                log.info(
                    "Caption '%s': %d specimen-less rows KEPT (view terms present, not "
                    "chart-like) and flagged for supervisor confirmation",
                    cap_label,
                    len(_nonexcl_mr),
                )

        # Batch locate: one API call per plate for all non-excluded teeth
        # Collect every target label for this plate up front so we can batch them.
        _batch_target_labels: list[str] = []
        _row_target_labels: list[str] = []  # parallel to meta_rows
        for mr in meta_rows:
            all_fig = mr.Figure or cap_label
            best_label, _, _, _ = _best_sub_panel(all_fig, sub_panel_map)
            tl = best_label or all_fig
            _row_target_labels.append(tl)
            # Line drawings are located/cropped like any tooth now, the drawing_only
            # classifier misfires on real photos, so we keep them and let the reviewer
            # exclude genuine drawings manually (they are flagged for supervisor below).
            if not mr.meta_excluded:
                _batch_target_labels.append(tl)

        _t_locate_start = time.monotonic()
        if _batch_target_labels:
            prefetched = prefetch_plate_locations(
                plate_info,
                _batch_target_labels,
                cap["text"],
                client,
                cache,
                sub_panel_map=sub_panel_map,
            )
            _stats["locate_calls"] += 1
            _stats["batch_hits"] += sum(
                1
                for lbl in _batch_target_labels
                if prefetched.get(lbl, {}).get("found")
            )
            _stats["fallbacks"] += sum(
                1
                for lbl in _batch_target_labels
                if not prefetched.get(lbl, {}).get("found")
            )
        else:
            prefetched = {}
        _stats["captions"] += 1
        log.debug(
            "Locate prefetch: %d labels in %.2fs (hits=%d fallbacks=%d)",
            len(_batch_target_labels),
            time.monotonic() - _t_locate_start,
            _stats["batch_hits"],
            _stats["fallbacks"],
        )

        caption_rows: list[ReviewRow] = []
        tooth_ids: list[int] = []

        for _row_idx, meta_row in enumerate(meta_rows):
            tooth_id = meta_row.Tooth_ID
            tooth_ids.append(tooth_id)

            # Pick the best single sub-panel for this specimen (re-use pre-computed label)
            all_fig_labels = meta_row.Figure or cap_label
            best_label, best_view, best_bbox, best_cusp_right = _best_sub_panel(
                all_fig_labels, sub_panel_map
            )
            # When no sub-panel map, fall back to the top-level view Gemini reported
            if best_view == "unclear" and not sub_panel_map:
                best_view = fallback_view
            target_label = _row_target_labels[_row_idx]

            # Reject occlusal/basal as primary view
            view_needs_sup = best_view in ("occlusal", "basal")

            # Crop + orient
            # Skip cropping only for excluded rows, no API calls, no disk writes.
            # Line drawings are cropped normally so the reviewer can see and judge them.
            if meta_row.meta_excluded:
                co = {
                    "meta_crop_path": None,
                    "meta_overlay_path": None,
                    "meta_crop_bbox": None,
                    "meta_crop_confidence": None,
                    "meta_crop_needs_manual": False,
                    "meta_proposed_rotation_deg": None,
                    "meta_proposed_mirror": False,
                    "meta_condition": None,
                    "meta_condition_needs_review": False,
                    "_needs_sup_crop": False,
                    "_orientation_reason": [],
                    "_needs_sup_orientation": False,
                }
            else:
                try:
                    co = _crop_and_orient(
                        plate_info=plate_info,
                        target_label=target_label,
                        caption_text=cap["text"],
                        client=client,
                        crops_dir=crops_dir,
                        tooth_id=tooth_id,
                        cache=cache,
                        prefetched_locate=prefetched,
                    )
                except RuntimeError as exc:
                    raise CheckpointError(str(exc)) from exc

            # Supervisor flag aggregation
            sup_reasons: list[str] = []
            if not_suitable and not meta_row.meta_excluded:
                sup_reasons.append("image quality unsuitable for outline analysis")
            if view_needs_sup:
                sup_reasons.append(
                    f"view is '{best_view}' (not suitable for shape analysis)"
                )
            if co["_needs_sup_crop"] and not meta_row.meta_excluded:
                sup_reasons.extend(co["_orientation_reason"])
            elif co["_needs_sup_orientation"]:
                sup_reasons.extend(co["_orientation_reason"])
            # Possible line drawing: kept (not auto-excluded) but flagged so the
            # reviewer can quickly confirm and manually exclude genuine drawings.
            if drawing_only and not meta_row.meta_excluded:
                sup_reasons.append(
                    "flagged as possible line drawing — verify and exclude if it is a drawing"
                )

            # Occurrence candidates (fossil only)
            auto_occ: str = ""
            occ_note = ""
            if occ_matcher and not meta_row.meta_is_modern:
                ref = meta_row.Reference or ""
                species = meta_row.Species or ""
                if ref and species:
                    candidates = occ_matcher.rank_candidates(ref, species, top_n=3)
                    if candidates:
                        top = candidates[0]
                        score = top.get("match_score", 0)
                        occ_no = str(top.get("occurrence_no", ""))
                        if score >= 0.7 and occ_no:
                            auto_occ = occ_no
                        occ_note = (
                            f"PBDB top match: occurrence_no={occ_no} score={score:.2f}"
                        )

            row_data = meta_row.model_dump()
            # Line drawings are not auto-excluded because the classifier
            # misfires on real photos. They are flagged for supervisor review above
            # so the reviewer can exclude genuine drawings by hand.

            # Mirrored is a FACTUAL record of whether the stored image has been
            # horizontally flipped so the crown tip faces left, NOT a guess about
            # the tooth's anatomy. At draft time the crop is stored exactly as cut
            # from the plate (unflipped), so the pipeline proposes no mirror and
            # records Mirrored="No". A flip only becomes a fact when it is actually
            # applied: either the pipeline flips the image (then Mirrored=Yes) or the
            # human flips it in the review UI (toggleMirror / approve set Mirrored to
            # match). No cusp-direction or jaw×side inference is performed here.
            co["meta_proposed_mirror"] = False
            mirror = False
            row_data.update(
                {
                    "meta_caption_index": cap_idx,
                    "meta_caption_label": cap.get("label") or "",
                    "meta_figure_path": plate_info["path"],
                    "meta_crop_path": co["meta_crop_path"],
                    "meta_overlay_path": co["meta_overlay_path"],
                    "meta_drawing_only": drawing_only,
                    "meta_needs_supervisor": bool(sup_reasons),
                    "meta_supervisor_reason": "; ".join(sup_reasons)
                    if sup_reasons
                    else None,
                    "meta_crop_bbox": co["meta_crop_bbox"],
                    "meta_crop_confidence": co["meta_crop_confidence"],
                    "meta_crop_needs_manual": co["meta_crop_needs_manual"],
                    "meta_proposed_rotation_deg": co["meta_proposed_rotation_deg"],
                    "meta_proposed_mirror": mirror,
                    "meta_condition": co["meta_condition"],
                    "meta_condition_needs_review": co["meta_condition_needs_review"],
                }
            )
            # Use best-view label as Figure; store all original labels in Notes area
            if best_label and best_label != all_fig_labels:
                row_data["Figure"] = best_label
            # Qualify the Figure with the caption's figure number so provenance
            # survives (bare panel letters like "A" become "8A" under "Fig. 8").
            row_data["Figure"] = _qualify_figure(
                row_data.get("Figure") or "", cap.get("label") or ""
            )
            # Set View from sub-panel analysis if not already filled by caption extractor
            if best_view not in ("unclear", "multiple") and not row_data.get("View"):
                row_data["View"] = best_view
            # Mirrored reflects the actual flip state of the stored crop, which at
            # draft time is always unflipped. Force "No" here (do not trust any
            # value carried in from the caption extractor, mirroring is not a
            # caption fact). It flips to "Yes" only when a flip is truly applied.
            row_data["Mirrored"] = "No"
            # Re-ingest-stable identity key (independent of the positional Tooth_ID).
            # Prefer specimen; fall back to species+figure so specimen-less panels
            # still get a distinct, reproducible key. Normalised (strip punctuation /
            # spaces, lowercase) so trivial formatting differences don't fork it.
            _paper_stem = Path(pdf_path).stem
            _spec_norm = re.sub(r"[.\s]+", "", (row_data.get("Specimen") or "")).lower()
            _panel = _spec_norm or (
                re.sub(r"\s+", "", (row_data.get("Species") or "")).lower()
                + "#"
                + str(row_data.get("Figure") or best_label or "")
            )
            row_data["meta_stable_key"] = (
                f"{_paper_stem}|{_panel}|{cap_idx}|{row_data.get('Figure') or ''}"
            )
            # Auto-fill PBDB occurrence if high-confidence match
            if auto_occ and not row_data.get("PBDB_occurrence"):
                row_data["PBDB_occurrence"] = auto_occ
            if occ_note:
                existing_notes = row_data.get("Notes") or ""
                row_data["Notes"] = (existing_notes + "\n" + occ_note).strip()

            final_row = ReviewRow(**row_data)
            caption_rows.append(final_row)

        # Within-caption dedup: if two rows share the same figure plate AND the
        # same crop bbox, blob-snapping picked the same region for different labels.
        # Neither crop can be trusted, route both to needs_manual_crop.
        _bbox_to_idxs: dict[str, list[int]] = {}
        for _idx, _cr in enumerate(caption_rows):
            _bbox = _cr.meta_crop_bbox
            _plate = _cr.meta_figure_path
            if _bbox and _plate:
                _k = f"{_plate}||{_bbox}"
                _bbox_to_idxs.setdefault(_k, []).append(_idx)
        for _k, _idxs in _bbox_to_idxs.items():
            if len(_idxs) < 2:
                continue
            _bbox_str = _k.split("||")[1]
            _collision_ids = [caption_rows[i].Tooth_ID for i in _idxs]

            # Blob-split recovery
            # The teeth collided because their (loose) locate boxes snapped to the
            # same detected blob. If each tooth's OWN pre-fetched locate box is a
            # DISTINCT region, re-crop each to its own box so we recover distinct
            # crops instead of throwing all of them to manual. Falls back to the
            # flag-all-manual path when the locate boxes also coincide (genuinely
            # ambiguous, e.g. duplicate sub-panel labels).
            _labels = [
                _row_target_labels[i] if i < len(_row_target_labels) else None
                for i in _idxs
            ]
            _boxes: list[tuple | None] = []
            for _lbl in _labels:
                _resp = prefetched.get(_lbl, {}) if _lbl else {}
                _bb = _resp.get("bbox") if _resp.get("found") else None
                _boxes.append(
                    _normalized_to_pixels(
                        _bb, plate_info["height"], plate_info["width"]
                    )
                    if _bb and len(_bb) == 4
                    else None
                )
            if all(b is not None for b in _boxes) and _boxes_pairwise_distinct(_boxes):
                _ok = True
                _updates: list[tuple[int, dict]] = []
                _plate_img = load_image(plate_info["bytes"])
                for _pos, _idx in enumerate(_idxs):
                    _box = _boxes[_pos]
                    _x, _y, _w, _h = _box
                    _sub = _plate_img[max(0, _y) : _y + _h, max(0, _x) : _x + _w]
                    if _sub.size == 0:
                        _ok = False
                        break
                    # Distinct provisional crop from this tooth's own locate box.
                    # Quality gate: a locate box that missed the tooth yields a near-
                    # empty crop (mostly painted/background). Measure the foreground
                    # fraction; if the box didn't actually capture a tooth, keep the
                    # provisional crop but leave it needs_manual so a blank/wrong crop
                    # never presents as done. Only clean captures (a real tooth blob)
                    # clear needs_manual, still flagged needs_supervisor for verify.
                    _sgray = (
                        cv2.cvtColor(_sub, cv2.COLOR_BGR2GRAY)
                        if _sub.ndim == 3
                        else _sub
                    )
                    _, _sbw = cv2.threshold(
                        _sgray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )
                    _fg = float(min((_sbw > 0).mean(), (_sbw == 0).mean()))
                    _captured = _fg >= 0.10
                    _tid = caption_rows[_idx].Tooth_ID
                    _cpath = str(crops_dir / f"{_tid}_crop.jpg")
                    cv2.imwrite(_cpath, _sub)
                    _updates.append(
                        (
                            _idx,
                            {
                                "meta_crop_bbox": "{},{},{},{}".format(*_box),
                                "meta_crop_path": _cpath,
                                "meta_crop_confidence": "medium"
                                if _captured
                                else "low",
                                "meta_crop_needs_manual": not _captured,
                                "meta_needs_supervisor": True,
                            },
                        )
                    )
                if _ok:
                    for _idx, _upd in _updates:
                        _cr = caption_rows[_idx]
                        _reason = (
                            "recovered via per-label locate box after blob "
                            "collision — verify crop"
                        )
                        _old = _cr.meta_supervisor_reason or ""
                        _upd["meta_supervisor_reason"] = (
                            (_old + "; " + _reason).lstrip("; ") if _old else _reason
                        )
                        caption_rows[_idx] = _cr.model_copy(update=_upd)
                    log.info(
                        "Blob-collision recovered: bbox %s split into %d distinct "
                        "per-label crops %s",
                        _bbox_str,
                        len(_idxs),
                        _collision_ids,
                    )
                    continue  # recovered, skip the flag-all-manual fallback

            log.warning(
                "Within-caption blob collision: bbox %s shared by %d teeth %s — flagging all needs_manual_crop",
                _bbox_str,
                len(_idxs),
                _collision_ids,
            )
            for _idx in _idxs:
                _cr = caption_rows[_idx]
                _reason = (
                    "blob-snap collision: same crop region assigned to multiple labels"
                )
                old_reason = _cr.meta_supervisor_reason or ""
                for _fld in ("meta_crop_path", "meta_overlay_path"):
                    _fpath = getattr(_cr, _fld, None)
                    if _fpath:
                        try:
                            import os as _os

                            _os.remove(_fpath)
                        except OSError:
                            pass
                caption_rows[_idx] = _cr.model_copy(
                    update={
                        "meta_crop_bbox": None,
                        "meta_crop_path": None,
                        "meta_overlay_path": None,
                        "meta_crop_confidence": None,
                        "meta_crop_needs_manual": True,
                        "meta_needs_supervisor": True,
                        "meta_supervisor_reason": (
                            (old_reason + "; " + _reason).lstrip("; ")
                            if old_reason
                            else _reason
                        ),
                    }
                )

        # Write this caption's rows immediately (checkpoint)
        queue.append_many(caption_rows, paper_hash=paper_hash)
        all_rows.extend(caption_rows)
        n_supervisor += sum(1 for r in caption_rows if r.meta_needs_supervisor)
        cache.mark_caption_done(str(pdf_path), cap_idx, tooth_ids)
        log.info("Caption '%s': %d row(s) queued", cap_label, len(caption_rows))

    # Multi-figure-plate guard
    # On scanned / dense pages one plate image holds SEVERAL figures, so a panel
    # located only by its letter can be cropped from the WRONG figure (e.g. Fig 8's
    # "A" vs Fig 9's "A" on the same page). We cannot always tell which is correct,
    # so flag every tooth whose plate is shared by >1 caption (figure) for
    # supervisor review, naming its figure so a human can correct the crop.
    _plate_caps: dict[str, set] = {}
    for r in all_rows:
        if r.meta_excluded or not r.meta_figure_path:
            continue
        _plate_caps.setdefault(r.meta_figure_path, set()).add(r.meta_caption_index)
    _shared = {
        p
        for p, caps in _plate_caps.items()
        if len({c for c in caps if c is not None}) >= 2
    }
    if _shared:
        _fig_upd: dict[str, dict] = {}
        for r in all_rows:
            if r.meta_excluded or r.meta_figure_path not in _shared:
                continue
            _n = len({c for c in _plate_caps[r.meta_figure_path] if c is not None})
            _figref = r.meta_caption_label or (
                f"Fig. {r.Figure}" if r.Figure else "this figure"
            )
            _reason = (
                f"plate shared by {_n} figures — verify this crop is from "
                f"{_figref} (panel {r.Figure})"
            )
            _old = r.meta_supervisor_reason or ""
            _fig_upd[str(r.Tooth_ID)] = {
                "meta_needs_supervisor": "True",
                "meta_supervisor_reason": (_old + "; " + _reason).lstrip("; ")
                if _old
                else _reason,
            }
        if _fig_upd:
            queue.update_rows(_fig_upd)
            n_supervisor += sum(
                1
                for r in all_rows
                if not r.meta_excluded
                and r.meta_figure_path in _shared
                and not r.meta_needs_supervisor
            )
            log.info(
                "Flagged %d teeth on multi-figure plates for supervisor review",
                len(_fig_upd),
            )

    # Cross-caption crop collision
    # The within-caption dedup only catches collisions inside ONE caption. When
    # the SAME crop region (plate + bbox) is assigned to teeth from DIFFERENT
    # captions/figures, at most one can be correct, the rest are wrong-figure
    # duplicate crops. Route them all to manual so a wrong crop never presents as
    # done (the "multiple teeth pulled from one crop" failure).
    _crop_groups: dict[tuple, list] = {}
    for r in all_rows:
        if r.meta_excluded or not r.meta_figure_path or not r.meta_crop_bbox:
            continue
        _crop_groups.setdefault((r.meta_figure_path, r.meta_crop_bbox), []).append(r)
    _dup_upd: dict[str, dict] = {}
    for (_plate, _bbox), _grp in _crop_groups.items():
        if len({r.meta_caption_index for r in _grp}) < 2:
            continue  # same-caption handled elsewhere / legitimately one tooth
        _figs = sorted({(r.meta_caption_label or r.Figure or "?") for r in _grp})
        _reason = (
            "identical crop assigned to multiple figures "
            f"({', '.join(_figs)}) — at most one is correct; re-crop"
        )
        for r in _grp:
            _old = r.meta_supervisor_reason or ""
            _dup_upd[str(r.Tooth_ID)] = {
                "meta_crop_needs_manual": "True",
                "meta_needs_supervisor": "True",
                "meta_crop_confidence": "needs_manual_crop",
                "meta_supervisor_reason": (_old + "; " + _reason).lstrip("; ")
                if _old
                else _reason,
            }
    if _dup_upd:
        queue.update_rows(_dup_upd)
        log.info(
            "Flagged %d cross-caption duplicate crops as needs_manual", len(_dup_upd)
        )

    # Step 5: Per-specimen table (jaw/side/sex/body_length)
    if all_rows and full_text:
        log.info("Extracting per-specimen metadata from paper text …")
        spec_table = extract_specimen_table(full_text, all_rows, client, cache)
        if spec_table:
            updates: dict[str, dict] = {}
            _SPEC_FIELDS = ("jaw", "side", "sex", "body_length", "length_type")
            _FIELD_MAP = {
                "jaw": "Jaw",
                "side": "Side",
                "sex": "Sex",
                "body_length": "Body_length",
                "length_type": "Length_type",
            }
            for row in all_rows:
                entry = spec_table.get(row.Tooth_ID)
                if not entry:
                    continue
                patch: dict[str, str] = {}
                for src, dst in _FIELD_MAP.items():
                    val = entry.get(src)
                    if val is not None and str(val).strip():
                        patch[dst] = str(val)
                if patch:
                    updates[str(row.Tooth_ID)] = patch
            if updates:
                queue.update_rows(updates)
                log.info("Patched specimen data for %d row(s)", len(updates))

    _elapsed = time.monotonic() - _t_paper_start
    log.info(
        "Ingest done: %d rows, %d skipped, %d need supervisor | "
        "%.1fs | captions=%d locate_calls=%d (batch_hits=%d fallbacks=%d)",
        len(all_rows),
        n_skipped,
        n_supervisor,
        _elapsed,
        _stats["captions"],
        _stats["locate_calls"],
        _stats["batch_hits"],
        _stats["fallbacks"],
    )
    return IngestResult(
        rows=all_rows,
        n_skipped=n_skipped,
        n_supervisor=n_supervisor,
        errors=errors,
        elapsed_sec=_elapsed,
        stats=_stats,
    )


# Caption extraction from plain text (scanned PDFs)

import re

_CAP_START_RE = re.compile(
    r"^(?:Fig(?:ure)?s?\.?\s*\d|Pl(?:ate)?s?\.?\s*\d|Abb\.?\s*\d|Taf\.?\s*\d)",
    re.IGNORECASE,
)
_CAP_LABEL_RE = re.compile(
    r"("
    r"(?:Fig(?:ure)?s?\.?\s*\d+(?:\s*[A-Za-z–\-])?)"
    r"|(?:Pl(?:ate)?s?\.?\s*\d+(?:\s*,?\s*[Ff]ig\.?\s*\d+(?:\s*[A-Za-z])?)?)"
    r"|(?:Abb\.?\s*\d+(?:\s*[A-Za-z–\-])?)"
    r"|(?:Taf\.?\s*\d+(?:\s*,?\s*[Ff]ig\.?\s*\d+(?:\s*[A-Za-z])?)?)"
    r")",
    re.IGNORECASE,
)
# Matches figure references ANYWHERE in a line, for papers where captions appear
# mid-paragraph (e.g. Thies 1981: "Holotypus: ... Abb. 1a, b; Lokalität 2...").
# Only used as a fallback when no block-start captions are found on a page.
_INLINE_FIG_RE = re.compile(
    r"\b((?:Abb\.?\s*|Taf\.?\s*|Fig(?:ure)?\.?\s*|Pl(?:ate)?\.?\s*)\d+[a-z,\s–\-]*)",
    re.IGNORECASE,
)


def _find_captions_from_text(text: str) -> list[dict]:
    """Extract captions from a flat text string (OCR output)."""
    captions: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not _CAP_START_RE.match(line):
            continue
        if len(line) < 30:
            continue
        m = _CAP_LABEL_RE.match(line)
        label = m.group(1).strip() if m else line[:20]
        captions.append(
            {
                "index": len(captions),
                "label": label,
                "text": line,
                "page": 1,  # page unknown from flat text; use 1 as fallback
            }
        )
    return captions


if __name__ == "__main__":
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    _PAPERS_DIR = Path(__file__).parents[2] / "papers"  # <repo>/papers/

    parser = argparse.ArgumentParser(
        description="Ingest a paper PDF into the review queue."
    )
    parser.add_argument(
        "pdf",
        help="Filename inside the papers/ folder (e.g. Smith_2023.pdf) or a full path",
    )
    parser.add_argument(
        "--queue", default=os.getenv("REVIEW_QUEUE_PATH", "review_queue.csv")
    )
    parser.add_argument("--db", default=os.getenv("QUEUE_DB_PATH", "queue.db"))
    parser.add_argument("--output-dir", default="review_data")
    parser.add_argument("--occurrences", default=None, help="Path to occurrences CSV")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rpm", type=float, default=10.0)
    args = parser.parse_args()

    # Resolve PDF: bare filename -> papers/ folder; otherwise use as-is
    pdf_arg = Path(args.pdf)
    if not pdf_arg.is_absolute() and not pdf_arg.exists():
        candidate = _PAPERS_DIR / pdf_arg
        if candidate.exists():
            pdf_arg = candidate
        else:
            parser.error(
                f"PDF not found at '{args.pdf}' or in papers/ folder ({candidate}). "
                "Drop your PDFs into the papers/ directory and pass just the filename."
            )

    _client = GeminiClient(dry_run=args.dry_run, rpm_limit=args.rpm)
    from shark_teeth.queue_db import QueueDB

    _queue = QueueDB(db_path=Path(args.db), csv_path=Path(args.queue))
    _occ = None
    if args.occurrences:
        from shark_teeth.occurrence_matcher import OccurrenceMatcher

        _occ = OccurrenceMatcher(args.occurrences)

    stem = pdf_arg.stem
    _out = Path(args.output_dir) / stem
    result = ingest_paper(pdf_arg, _queue, _client, _out, occ_matcher=_occ)
    print(f"\nRows:       {len(result.rows)}")
    print(f"Skipped:    {result.n_skipped}")
    print(f"Supervisor: {result.n_supervisor}")
    if result.errors:
        for e in result.errors:
            print(f"ERROR: {e}")
