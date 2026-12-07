"""Extracts candidate figure images from a paper PDF and has Gemini Flash rank them for
tooth digitization, leaving the choice to a person.

Ranking criteria
  - completeness:  root + crown both fully visible
  - contrast:      clean background, sharp edges, good resolution
  - view:          labial (preferred) > lingual > other
  - suitability:   overall fitness for SHAPE contour tracing

PDF image extraction strategy
------------------------------
Papers often embed two image layers per page:
  1. A full-page raster background (2550×3450 px for letter-size at 300 dpi)
  2. Smaller JPEG figures (the actual plates/photos)
We filter out the full-page backgrounds using a configurable size threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz

from shark_teeth.gemini_client import GeminiClient, FLASH

log = logging.getLogger(__name__)

# Pixel area above which an image is treated as a full-page background scan
# (2550 × 3450 = 8,797,500 for 300-dpi letter; we threshold at ~4 MP)
_FULLPAGE_AREA_THRESHOLD = 4_000_000

# Minimum image area to consider (skip tiny icons / decorations)
_MIN_AREA = 10_000

# Maximum images to send in a single Gemini call (free-tier token budget)
_BATCH_SIZE = 4


# Data classes


@dataclass
class FigureImage:
    xref: int
    image_bytes: bytes
    mime_type: str  # "image/jpeg" or "image/png"
    page: int  # 1-based
    width: int
    height: int
    batch_index: int = 0  # index within the vision call (set during ranking)


@dataclass
class PrescreenResult:
    figure: FigureImage
    rank: int  # 1 = best
    completeness: str  # high / medium / low
    contrast: str  # high / medium / low
    view: str  # labial / lingual / dorsal / ventral / unclear
    suitable: bool
    score: float  # composite 0.0–1.0
    notes: str = ""


# Image extraction


def _mime(ext: str) -> str:
    return "image/png" if ext.lower() == "png" else "image/jpeg"


def extract_figures(
    pdf_path: str | Path,
    pages: list[int] | None = None,
) -> list[FigureImage]:
    """
    Extract candidate figure images from a PDF, skipping full-page backgrounds.

    Parameters
    ----------
    pdf_path: Path to the PDF.
    pages:    1-based page numbers to scan. If None, scans the whole document.

    Returns
    -------
    List of FigureImage objects, in page order.
    """
    doc = fitz.open(pdf_path)
    results: list[FigureImage] = []
    seen_xrefs: set[int] = set()

    for page_num, page in enumerate(doc, start=1):
        if pages and page_num not in pages:
            continue
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            raw = doc.extract_image(xref)
            w, h = raw["width"], raw["height"]
            area = w * h

            if area >= _FULLPAGE_AREA_THRESHOLD:
                log.debug(
                    "Page %d xref=%d: skipping full-page scan (%dx%d)",
                    page_num,
                    xref,
                    w,
                    h,
                )
                continue
            if area < _MIN_AREA:
                log.debug(
                    "Page %d xref=%d: skipping tiny image (%dx%d)", page_num, xref, w, h
                )
                continue

            results.append(
                FigureImage(
                    xref=xref,
                    image_bytes=raw["image"],
                    mime_type=_mime(raw["ext"]),
                    page=page_num,
                    width=w,
                    height=h,
                )
            )
            log.debug(
                "Page %d xref=%d: extracted %dx%d %s (%d B)",
                page_num,
                xref,
                w,
                h,
                raw["ext"],
                len(raw["image"]),
            )

    log.info(
        "Extracted %d candidate figure image(s) from %s",
        len(results),
        Path(pdf_path).name,
    )
    return results


# Gemini vision ranking

_RANK_SYSTEM = (
    "You are a paleontology research assistant evaluating shark tooth images "
    "for digitization suitability. Return ONLY valid JSON, no prose."
)

_RANK_PROMPT_TMPL = """\
Evaluate the following {n} image(s) of shark teeth (species: {species}).
For each image, rate these criteria and return a JSON array with one object per image.

Criteria:
- completeness: are root and crown BOTH fully visible? ("high" / "medium" / "low")
- contrast: is the background clean and edges sharp? ("high" / "medium" / "low")
- view: what anatomical view is shown?
    "labial" (preferred for digitization) / "lingual" / "dorsal" / "ventral" /
    "occlusal" / "multiple" (plate with many) / "unclear"
- suitable: overall — is this image suitable for contour tracing in SHAPE? (true/false)
- notes: one sentence of relevant observation (e.g. "shadow obscures root base")

Return format (strictly):
[
  {{"image_index": 1, "completeness": "...", "contrast": "...", "view": "...", "suitable": true, "notes": "..."}},
  ...
]

Images are numbered 1 to {n} in the order provided.
"""

_SCORE_WEIGHTS = {
    "completeness": {"high": 1.0, "medium": 0.5, "low": 0.0},
    "contrast": {"high": 1.0, "medium": 0.5, "low": 0.0},
    "view": {
        "labial": 1.0,
        "lingual": 0.7,
        "dorsal": 0.3,
        "ventral": 0.3,
        "occlusal": 0.2,
        "multiple": 0.4,
        "unclear": 0.1,
    },
}


def _composite_score(item: dict) -> float:
    c = _SCORE_WEIGHTS["completeness"].get(item.get("completeness", "").lower(), 0.3)
    k = _SCORE_WEIGHTS["contrast"].get(item.get("contrast", "").lower(), 0.3)
    v = _SCORE_WEIGHTS["view"].get(item.get("view", "").lower(), 0.1)
    suitable_bonus = 1.0 if item.get("suitable") else 0.0
    return round(0.35 * c + 0.30 * k + 0.25 * v + 0.10 * suitable_bonus, 4)


def rank_figures(
    figures: list[FigureImage],
    species: str,
    client: GeminiClient,
) -> list[PrescreenResult]:
    """
    Send candidate figures to Gemini Flash vision and return a ranked list.

    Processes in batches of up to _BATCH_SIZE images per API call.
    Returns all results sorted by descending score (rank 1 = best).
    """
    if not figures:
        return []

    all_results: list[PrescreenResult] = []
    base_index = 0

    for batch_start in range(0, len(figures), _BATCH_SIZE):
        batch = figures[batch_start : batch_start + _BATCH_SIZE]
        for i, fig in enumerate(batch):
            fig.batch_index = i + 1  # 1-based within this call

        prompt = _RANK_PROMPT_TMPL.format(n=len(batch), species=species)
        images_arg = [(fig.image_bytes, fig.mime_type) for fig in batch]

        raw = client.generate_json_with_images(
            prompt, images_arg, model=FLASH, system_instruction=_RANK_SYSTEM
        )

        if not isinstance(raw, list):
            log.warning("Unexpected vision response type %s; skipping batch", type(raw))
            continue

        for item in raw:
            idx = item.get("image_index", 1) - 1  # convert to 0-based
            if not (0 <= idx < len(batch)):
                continue
            fig = batch[idx]
            score = _composite_score(item)
            all_results.append(
                PrescreenResult(
                    figure=fig,
                    rank=0,  # assigned after sorting
                    completeness=item.get("completeness", "unknown"),
                    contrast=item.get("contrast", "unknown"),
                    view=item.get("view", "unclear"),
                    suitable=bool(item.get("suitable", False)),
                    score=score,
                    notes=item.get("notes", ""),
                )
            )
        base_index += len(batch)

    all_results.sort(key=lambda r: r.score, reverse=True)
    for i, r in enumerate(all_results):
        r.rank = i + 1

    return all_results


def prescreen_paper(
    pdf_path: str | Path,
    species: str,
    client: GeminiClient,
    pages: list[int] | None = None,
) -> list[PrescreenResult]:
    """
    End-to-end pipeline: extract figures from a paper and rank them.

    Parameters
    ----------
    pdf_path: Path to the PDF.
    species:  Species name (informs the ranking prompt).
    client:   GeminiClient instance.
    pages:    1-based page numbers to restrict extraction. If None, scans all pages.
    """
    figures = extract_figures(pdf_path, pages=pages)
    if not figures:
        log.warning("No candidate figures found in %s", Path(pdf_path).name)
        return []
    return rank_figures(figures, species, client)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Rank tooth figure images from a paper PDF."
    )
    parser.add_argument("pdf", help="Path to the PDF")
    parser.add_argument("--species", default="unknown", help="Species name for context")
    parser.add_argument(
        "--pages", help="Comma-separated 1-based page numbers (e.g. 5,8)"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rpm", type=float, default=10.0)
    args = parser.parse_args()

    pages = [int(p) for p in args.pages.split(",")] if args.pages else None
    client = GeminiClient(dry_run=args.dry_run, rpm_limit=args.rpm)

    results = prescreen_paper(args.pdf, args.species, client, pages=pages)
    print(
        f"\n{'Rank':<5} {'Score':<7} {'View':<10} {'Complete':<10} {'Contrast':<10} {'Suitable':<9} Page  Notes"
    )
    print("-" * 80)
    for r in results:
        print(
            f"{r.rank:<5} {r.score:<7.3f} {r.view:<10} {r.completeness:<10} "
            f"{r.contrast:<10} {str(r.suitable):<9} {r.figure.page:<5} {r.notes[:50]}"
        )
