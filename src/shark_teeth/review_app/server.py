"""FastAPI backend of the browser review app, where a person approves, edits, recrops or
excludes each tooth.

Routes
------
GET  /                              → index.html
GET  /review_data/{path}            → serve images from the data directory
GET  /api/papers                    → list papers with per-paper stats
GET  /api/paper/{paper_id}/teeth    → all rows for one paper
GET  /api/tooth/{tooth_id}          → full tooth data + occurrence candidates
PATCH /api/tooth/{tooth_id}         → patch metadata fields
POST  /api/tooth/{tooth_id}/exclude → mark excluded
POST  /api/tooth/{tooth_id}/approve → approve + write final BMP
POST  /api/tooth/{tooth_id}/recrop  → re-crop with a new bounding box
GET  /api/all                       → all rows (results table view)
GET  /api/worker/status             → worker progress
GET  /api/events                    → SSE stream (paper_ready, ingest_progress)

Design rules (mirrors the ingestion guardrails)
---------
- The server only reads/writes via QueueDB and re-runs existing pipeline
  functions.  It never writes to the master Google Sheet.
- An excluded row can never be approved (returns 400).
- Approving a row sets meta_approved=True and saves the final oriented BMP
  to meta_bmp_path, but does NOT call ToothCommitter.
- The worker INSERTs new rows; the review app only UPDATEs existing ones.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from shark_teeth.image_processing import apply_rotation_mirror
from shark_teeth.plate_cropper import crop_tooth_from_plate
from shark_teeth.queue_db import QueueDB

log = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"
_PLATE_MAX_PX = 800  # display width cap (client sends bbox in this coordinate space)

# Pydantic request bodies


class PatchBody(BaseModel):
    fields: dict[str, Any]


class ExcludeBody(BaseModel):
    reason: str = ""


class ApproveBody(BaseModel):
    rotation_deg: float = 0.0
    mirror: bool = False


class RecropBody(BaseModel):
    # Bbox in DISPLAY pixel coords (client-side, already at capped width)
    x: float
    y: float
    w: float
    h: float
    display_width: float  # actual rendered width so server can compute scale
    plate_path: str | None = None  # crop from THIS plate instead of the tooth's
    # stored one (for teeth pulled from the wrong figure)


# App factory


def create_app(
    queue_path: str | Path = "review_queue.csv",
    data_dir: str | Path = "review_data",
    occ_csv: str | Path | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    queue_path = Path(queue_path)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # QueueDB: db_path defaults to queue_path with .db extension
    _db_path = Path(db_path) if db_path else queue_path.with_suffix(".db")
    db = QueueDB(db_path=_db_path, csv_path=queue_path)

    # Optional: show ONLY the new fixed-pipeline run. meta_caption_index is set by
    # the fixed ingestion path only, so pre-fix (stale) rows are hidden. Reviewer
    # edits/approvals still write straight through to the same queue.db by Tooth_ID.
    if os.getenv("REVIEW_ONLY_FIXED_RUN", "").strip().lower() in ("1", "true", "yes"):
        # meta_caption_index marks the fixed-run path, but it is set by BOTH the old
        # (per-label / v1-holistic) crop run and the new v2-holistic run. To exclude
        # stale crops, also require draft_at >= REVIEW_MIN_DRAFT_AT (UTC, "YYYY-MM-DD
        # HH:MM...", string compare is valid for this ISO-ish format). Rows redone
        # by the v2 rollout get a fresh draft_at and reappear automatically.
        _min_draft = os.getenv("REVIEW_MIN_DRAFT_AT", "").strip()
        _orig_read_all = db.read_all

        def _read_all_fixed():
            out = []
            for r in _orig_read_all():
                v = str(r.get("meta_caption_index", "")).strip()
                if not v or v.lower() in ("none", "null"):
                    continue
                if _min_draft and str(r.get("draft_at", "")).strip() < _min_draft:
                    continue
                out.append(r)
            return out

        db.read_all = _read_all_fixed  # type: ignore[method-assign]
        log.info(
            "Review app: REVIEW_ONLY_FIXED_RUN enabled (min draft_at=%r) — v2 crop rows only",
            _min_draft or "(none)",
        )

    occ_matcher = None
    if occ_csv:
        from shark_teeth.occurrence_matcher import OccurrenceMatcher

        occ_matcher = OccurrenceMatcher(occ_csv)

    app = FastAPI(title="Shark Teeth Review")

    # PDF page-count cache (keyed by pdf path) so paging back/forth through source
    # pages in the reviewer doesn't reopen the PDF on every click.
    _pdf_page_counts: dict[str, int] = {}

    # Never let the browser cache crop/plate images or the app HTML: a re-crop
    # overwrites the same filename, so a cached copy would keep showing the stale
    # (pre-recrop) image even after the crop was correctly saved.
    @app.middleware("http")
    async def _no_cache(request: Request, call_next):
        response = await call_next(request)
        p = request.url.path
        if p == "/" or p.startswith("/review_data") or p.startswith("/api"):
            response.headers["Cache-Control"] = (
                "no-store, no-cache, must-revalidate, max-age=0"
            )
            response.headers["Pragma"] = "no-cache"
        return response

    # Serve images from the review_data directory
    if data_dir.exists():
        app.mount(
            "/review_data", StaticFiles(directory=str(data_dir)), name="review_data"
        )

    # Index

    @app.get("/", response_class=FileResponse)
    def root():
        return FileResponse(_STATIC_DIR / "index.html")

    def _queue() -> QueueDB:
        return db

    def _get_row(tooth_id: int) -> dict:
        rows = _queue().read_all()
        for r in rows:
            if str(r.get("Tooth_ID", "")) == str(tooth_id):
                return r
        raise HTTPException(status_code=404, detail=f"Tooth_ID {tooth_id} not found")

    def _truthy(val) -> bool:
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("true", "1", "yes")

    # All rows (results view)

    @app.get("/api/all")
    def all_rows():
        """Return every row in the queue for the results table view."""
        rows = _queue().read_all()
        result = []
        for r in rows:
            result.append(
                {
                    "Tooth_ID": r.get("Tooth_ID"),
                    "Species": r.get("Species"),
                    "Figure": r.get("Figure"),
                    "View": r.get("View"),
                    "Jaw": r.get("Jaw"),
                    "Side": r.get("Side"),
                    "Position": r.get("Position"),
                    "Specimen": r.get("Specimen"),
                    "Reference": r.get("Reference"),
                    "Notes": r.get("Notes"),
                    "meta_approved": _truthy(r.get("meta_approved", False)),
                    "meta_excluded": _truthy(r.get("meta_excluded", False)),
                    "meta_exclusion_reason": r.get("meta_exclusion_reason"),
                    "meta_needs_supervisor": _truthy(
                        r.get("meta_needs_supervisor", False)
                    ),
                    "meta_committed": _truthy(r.get("meta_committed", False)),
                    "meta_source_pdf": r.get("meta_source_pdf"),
                }
            )
        return result

    # Papers list

    @app.get("/api/papers")
    def list_papers():
        rows = _queue().read_all()
        by_paper: dict[str, list[dict]] = {}
        for r in rows:
            pdf = r.get("meta_source_pdf") or "unknown"
            by_paper.setdefault(pdf, []).append(r)

        result = []
        for pdf, paper_rows in sorted(by_paper.items()):
            stem = Path(pdf).stem
            n_total = len(paper_rows)
            n_approved = sum(
                1 for r in paper_rows if _truthy(r.get("meta_approved", False))
            )
            n_excluded = sum(
                1 for r in paper_rows if _truthy(r.get("meta_excluded", False))
            )
            n_supervisor = sum(
                1 for r in paper_rows if _truthy(r.get("meta_needs_supervisor", False))
            )
            n_committed = sum(
                1 for r in paper_rows if _truthy(r.get("meta_committed", False))
            )
            n_pending = n_total - n_approved - n_excluded
            if n_total > 0 and n_total == n_excluded:
                continue  # skip papers where every tooth is excluded
            result.append(
                {
                    "id": stem,
                    "pdf_path": pdf,
                    "n_total": n_total,
                    "n_approved": n_approved,
                    "n_excluded": n_excluded,
                    "n_supervisor": n_supervisor,
                    "n_committed": n_committed,
                    "n_pending": n_pending,
                }
            )
        return result

    # Teeth for one paper

    @app.get("/api/paper/{paper_id}/teeth")
    def paper_teeth(paper_id: str):
        rows = _queue().read_all()
        result = []
        for r in rows:
            pdf = r.get("meta_source_pdf") or "unknown"
            if Path(pdf).stem == paper_id and not _truthy(
                r.get("meta_excluded", False)
            ):
                result.append(_row_summary(r))
        return result

    @app.get("/api/paper/{paper_id}/plates")
    def paper_plates(paper_id: str):
        """Every plate image in the paper, each labeled with the figure(s) on it.
        Lets a reviewer whose tooth was cropped from the WRONG figure browse all
        plates, find the correct one, and re-crop from it. Includes plates with no
        auto-cropped teeth (a mis-pulled tooth's correct plate may be one of them)."""
        rows = _queue().read_all()
        plate_figs: dict[str, set] = {}
        figures_dir: Path | None = None
        for r in rows:
            if Path(r.get("meta_source_pdf") or "").stem != paper_id:
                continue
            fp = r.get("meta_figure_path") or ""
            if not fp:
                continue
            if figures_dir is None:
                figures_dir = Path(fp).parent
            lbl = (r.get("meta_caption_label") or "").strip()
            plate_figs.setdefault(Path(fp).name, set())
            if lbl:
                plate_figs[Path(fp).name].add(lbl)

        plates = []
        _exts = (".jpg", ".jpeg", ".png", ".bmp", ".jpx", ".tif", ".tiff")
        if figures_dir and figures_dir.exists():
            for img_path in sorted(figures_dir.iterdir()):
                if img_path.suffix.lower() not in _exts:
                    continue
                im = cv2.imread(str(img_path))
                h, w = im.shape[:2] if im is not None else (0, 0)
                figs = sorted(plate_figs.get(img_path.name, set()))
                _pm = re.search(r"page0*(\d+)", img_path.name)
                page_lbl = f"p.{_pm.group(1)}" if _pm else img_path.stem
                plates.append(
                    {
                        "path": str(img_path),
                        "name": img_path.name,
                        "figures": figs,
                        "label": ", ".join(figs)
                        if figs
                        else f"{page_lbl} (no figure detected)",
                        "page": page_lbl,
                        "w": w,
                        "h": h,
                    }
                )
        return plates

    @app.get("/api/tooth/{tooth_id}/pdf_page")
    def tooth_pdf_page(
        tooth_id: int, plate: str | None = None, page: int | None = None
    ):
        """Render a source-PDF page so the reviewer can read the caption / position
        wording in context. The figure's own page is parsed from the figure filename
        ('page012_xref…' -> p.12); the optional ``page`` query param overrides it so the
        reviewer can flip to the PREVIOUS or NEXT page when the caption sits on a
        different page than the plate. Pages render lazily via PyMuPDF and cache as
        PNGs under the paper's pdf_pages/ dir. ``base_page`` is the figure's own page;
        ``n_pages`` bounds navigation."""
        row = _get_row(tooth_id)
        src = (row.get("meta_source_pdf") or "").strip()
        fig = (plate or row.get("meta_figure_path") or "").strip()
        m = re.search(r"page0*(\d+)", Path(fig).name) if fig else None
        if not m or not src:
            raise HTTPException(
                status_code=404, detail="No source page is known for this figure"
            )
        base_page = int(m.group(1))
        pdf_path = Path(src)
        if not pdf_path.exists():
            raise HTTPException(
                status_code=404, detail=f"Source PDF not found: {pdf_path.name}"
            )

        # Total page count, cached in-process so paging back/forth doesn't reopen
        # the PDF on every click.
        n_pages = _pdf_page_counts.get(str(pdf_path))
        if n_pages is None:
            try:
                import pymupdf as fitz

                with fitz.open(str(pdf_path)) as doc:
                    n_pages = doc.page_count
                _pdf_page_counts[str(pdf_path)] = n_pages
            except Exception as exc:
                log.warning("PDF open failed for tooth %d: %s", tooth_id, exc)
                raise HTTPException(
                    status_code=500, detail="Could not open the PDF"
                ) from exc

        # Which page to show: explicit override (prev/next navigation) or the figure's
        # own page. Clamp into range so end-of-document clicks are harmless.
        want = base_page if page is None else int(page)
        want = max(1, min(want, n_pages))

        out_dir = data_dir / pdf_path.stem / "pdf_pages"
        out_png = out_dir / f"p{want:03d}.png"
        if not out_png.exists():
            try:
                import pymupdf as fitz

                out_dir.mkdir(parents=True, exist_ok=True)
                with fitz.open(str(pdf_path)) as doc:
                    doc[want - 1].get_pixmap(dpi=140).save(str(out_png))
            except Exception as exc:
                log.warning("PDF page render failed for tooth %d: %s", tooth_id, exc)
                raise HTTPException(
                    status_code=500, detail="Could not render the PDF page"
                ) from exc
        return {
            "page": want,
            "base_page": base_page,
            "n_pages": n_pages,
            "path": str(out_png),
        }

    def _row_summary(r: dict) -> dict:
        """Thin summary for list views, only fields needed for navigation."""
        return {
            "Tooth_ID": r.get("Tooth_ID"),
            "Species": r.get("Species"),
            "Figure": r.get("Figure"),
            "meta_approved": _truthy(r.get("meta_approved", False)),
            "meta_excluded": _truthy(r.get("meta_excluded", False)),
            "meta_needs_supervisor": _truthy(r.get("meta_needs_supervisor", False)),
            "meta_committed": _truthy(r.get("meta_committed", False)),
            "meta_crop_path": r.get("meta_crop_path"),
            "meta_condition": r.get("meta_condition"),
        }

    # Single tooth

    @app.get("/api/tooth/{tooth_id}")
    def get_tooth(tooth_id: int):
        row = _get_row(tooth_id)
        result = dict(row)

        # Convert bool-ish strings for the client. Case-insensitive: some writers
        # (e.g. the supervisor/mirror toggle PATCHes) send JS's String(bool), which
        # is lowercase ("true"/"false"), an exact "True"/"False" match missed those,
        # so the field stayed a raw string and the frontend's ===true / ==='True'
        # checks silently failed to update the status badge. Also self-heals any
        # rows already written with lowercase values.
        for k in list(result):
            if (
                k.startswith("meta_")
                and isinstance(result[k], str)
                and result[k].strip().lower() in ("true", "false")
            ):
                result[k] = result[k].strip().lower() == "true"

        # Occurrence candidates (fossil only, lazy)
        result["occurrence_candidates"] = []
        if occ_matcher and not _truthy(row.get("meta_is_modern", False)):
            ref = row.get("Reference") or ""
            species = row.get("Species") or ""
            if ref and species:
                try:
                    result["occurrence_candidates"] = occ_matcher.rank_candidates(
                        ref, species, top_n=5
                    )
                except Exception as exc:
                    log.warning("Occurrence lookup failed: %s", exc)

        # Plate image dimensions for scale computation
        plate_path = row.get("meta_figure_path")
        if plate_path and Path(plate_path).exists():
            img = cv2.imread(plate_path)
            if img is not None:
                h, w = img.shape[:2]
                result["_plate_original_w"] = w
                result["_plate_original_h"] = h
                result["_plate_display_w"] = min(_PLATE_MAX_PX, w)

        # Every figure on THIS plate (siblings sharing meta_figure_path), each with
        # its figure number + crop box, so the reviewer can see which region is which
        # figure and crop the right one manually, especially on multi-figure plates.
        result["plate_figures"] = []
        if plate_path:
            for r in _queue().read_all():
                if r.get("meta_figure_path") != plate_path:
                    continue
                if str(r.get("meta_excluded")) in ("True", "1"):
                    continue
                bb = None
                raw_bb = (r.get("meta_crop_bbox") or "").split(",")
                if len(raw_bb) == 4:
                    try:
                        bb = [int(float(v)) for v in raw_bb]
                    except ValueError:
                        bb = None
                result["plate_figures"].append(
                    {
                        "tooth_id": int(r.get("Tooth_ID")),
                        "figure": r.get("Figure") or "",
                        "caption_label": r.get("meta_caption_label") or "",
                        "bbox": bb,
                        "needs_manual": str(r.get("meta_crop_needs_manual"))
                        in ("True", "1"),
                        "is_current": str(r.get("Tooth_ID")) == str(tooth_id),
                    }
                )

        return result

    # Patch fields

    @app.patch("/api/tooth/{tooth_id}")
    def patch_tooth(tooth_id: int, body: PatchBody):
        _get_row(tooth_id)  # 404 if missing
        # Disallow patching approval/commit state via this generic endpoint
        for forbidden in ("meta_approved", "meta_committed"):
            body.fields.pop(forbidden, None)
        q = _queue()
        try:
            q.update_rows({str(tooth_id): body.fields})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    # Exclude

    @app.post("/api/tooth/{tooth_id}/exclude")
    def exclude_tooth(tooth_id: int, body: ExcludeBody):
        row = _get_row(tooth_id)
        # Only a row already written to the master sheet is locked; every other
        # decision can be revised (e.g. exclude a row you previously approved).
        if _truthy(row.get("meta_committed", False)):
            raise HTTPException(
                status_code=400,
                detail="Cannot change a row already committed to the sheet",
            )
        updates: dict[str, Any] = {
            "meta_excluded": "True",
            "meta_approved": "False",  # excluding overrides a prior approval
            "meta_orientation_confirmed": "False",
        }
        if body.reason:
            updates["meta_exclusion_reason"] = body.reason
        _queue().update_rows({str(tooth_id): updates})
        return {"ok": True}

    # Approve

    @app.post("/api/tooth/{tooth_id}/approve")
    def approve_tooth(tooth_id: int, body: ApproveBody):
        row = _get_row(tooth_id)
        # Approving overrides a prior exclusion (decisions are reversible); only a
        # row already committed to the master sheet is locked.
        if _truthy(row.get("meta_committed", False)):
            raise HTTPException(
                status_code=400,
                detail="Cannot change a row already committed to the sheet",
            )

        # Generate final BMP from the stored crop
        crop_path = row.get("meta_crop_path")
        bmp_path: str | None = None

        if crop_path and Path(crop_path).exists():
            out_bmp = Path(crop_path).with_suffix(".bmp")
            try:
                final = apply_rotation_mirror(crop_path, body.rotation_deg, body.mirror)
                cv2.imwrite(str(out_bmp), final)
                bmp_path = str(out_bmp)
            except Exception as exc:
                log.warning("BMP generation failed for tooth %d: %s", tooth_id, exc)

        updates: dict[str, Any] = {
            "meta_approved": "True",
            "meta_excluded": "False",  # approving overrides a prior exclusion
            "meta_proposed_rotation_deg": str(body.rotation_deg),
            "meta_proposed_mirror": str(body.mirror),
            "meta_orientation_confirmed": "True",
            "Mirrored": "Yes" if body.mirror else "No",
        }
        if bmp_path:
            updates["meta_bmp_path"] = bmp_path

        _queue().update_rows({str(tooth_id): updates})
        return {"ok": True, "bmp_path": bmp_path}

    # Re-crop

    @app.post("/api/tooth/{tooth_id}/recrop")
    def recrop_tooth(tooth_id: int, body: RecropBody):
        row = _get_row(tooth_id)
        if _truthy(row.get("meta_committed", False)):
            raise HTTPException(
                status_code=400,
                detail="Cannot re-crop a row already committed to the sheet",
            )

        # Allow cropping from a DIFFERENT plate (tooth pulled from the wrong figure).
        # Restrict to files under the review data dir to prevent path traversal.
        plate_path = row.get("meta_figure_path")
        chosen = (body.plate_path or "").strip()
        if chosen:
            _cp = Path(chosen).resolve()
            _root = data_dir.resolve()
            if _root in _cp.parents and _cp.exists():
                plate_path = str(_cp)
            else:
                raise HTTPException(status_code=400, detail="Invalid plate_path")
        if not plate_path or not Path(plate_path).exists():
            raise HTTPException(
                status_code=400, detail="No plate image found for this tooth"
            )

        plate = cv2.imread(plate_path)
        if plate is None:
            raise HTTPException(status_code=500, detail="Could not read plate image")

        orig_w = plate.shape[1]
        display_w = body.display_width or min(_PLATE_MAX_PX, orig_w)
        scale = orig_w / display_w

        # Convert display coords -> original pixel coords
        bbox = (
            int(body.x * scale),
            int(body.y * scale),
            int(body.w * scale),
            int(body.h * scale),
        )

        crop_result = crop_tooth_from_plate(
            plate_source=plate_path,
            target_label=row.get("Figure") or "",
            caption_text=row.get("meta_caption_text") or "",
            client=None,
            auto_crop=False,
            manual_bbox=bbox,
            margin=0,
        )

        if not crop_result.success or crop_result.cropped is None:
            raise HTTPException(
                status_code=422,
                detail=f"Crop failed: {crop_result.flag_reason}",
            )

        crop_dir = Path(plate_path).parent.parent / "crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_path = str(crop_dir / f"{tooth_id}_crop.jpg")
        cv2.imwrite(crop_path, crop_result.cropped)

        overlay_path: str | None = None
        if crop_result.overlay_image is not None:
            overlay_path = str(crop_dir / f"{tooth_id}_overlay.jpg")
            cv2.imwrite(overlay_path, crop_result.overlay_image)

        # Re-run orientation for the rotation suggestion only. Mirroring is NOT
        # guessed: a fresh crop is unflipped, so the proposed mirror is always
        # False and Mirrored is "No" until the human flips it in the UI (which sets
        # both meta_proposed_mirror and Mirrored) or approves with mirror=True.
        rotation: float | None = None
        mirror = False
        try:
            from shark_teeth.image_processing import process_image

            proc = process_image(crop_result.cropped)
            rotation = proc.proposed_rotation_deg
        except Exception as exc:
            log.warning("Re-orientation failed: %s", exc)

        bbox_str = "{},{},{},{}".format(*bbox)
        updates: dict[str, Any] = {
            "meta_crop_path": crop_path,
            "meta_crop_bbox": bbox_str,
            "meta_crop_confidence": "high",
            "meta_crop_needs_manual": "False",
            "meta_orientation_confirmed": "False",
            # Re-cropping changes the image, so a prior approval no longer applies,
            # the reviewer must re-approve the new crop.
            "meta_approved": "False",
            # Fresh crop is unflipped -> mirror state resets to No.
            "meta_proposed_mirror": "False",
            "Mirrored": "No",
        }
        # If the reviewer cropped from a different plate, record it so the crop's
        # provenance (and any future re-crop) points at the correct figure.
        if chosen and plate_path != row.get("meta_figure_path"):
            updates["meta_figure_path"] = plate_path
        if overlay_path:
            updates["meta_overlay_path"] = overlay_path
        if rotation is not None:
            updates["meta_proposed_rotation_deg"] = str(rotation)

        _queue().update_rows({str(tooth_id): updates})

        return {
            "ok": True,
            "crop_path": crop_path,
            "overlay_path": overlay_path,
            "proposed_rotation_deg": rotation,
            "proposed_mirror": mirror,
        }

    # Worker status

    @app.get("/api/worker/status")
    def worker_status():
        papers = db.list_papers()
        ready = [p for p in papers if p["status"] == "ready"]
        ingesting = [p for p in papers if p["status"] == "ingesting"]
        failed = [p for p in papers if p["status"] == "failed"]
        return {
            "n_ready": len(ready),
            "n_ingesting": len(ingesting),
            "n_failed": len(failed),
            "ingesting": [
                {
                    "filename": p["filename"],
                    "n_done": p["n_done"],
                    "n_teeth": p["n_teeth"],
                }
                for p in ingesting
            ],
            "failed": [
                {"filename": p["filename"], "error": p["error"]} for p in failed
            ],
        }

    # SSE event stream

    @app.get("/api/events")
    async def sse_events(request: Request):
        """
        Server-Sent Events stream.

        Events emitted
        --------------
        paper_ready      — a new paper just became fully ingested and reviewable
        ingest_progress  — periodic heartbeat while papers are being ingested
        """

        async def generate():
            # Seed with already-ready papers so we don't re-announce them
            loop = asyncio.get_event_loop()
            seen_ready: set[str] = {
                p["paper_hash"]
                for p in await loop.run_in_executor(None, db.list_papers)
                if p["status"] == "ready"
            }

            while True:
                if await request.is_disconnected():
                    break

                papers = await loop.run_in_executor(None, db.list_papers)

                # Announce newly-ready papers
                for p in papers:
                    if p["status"] == "ready" and p["paper_hash"] not in seen_ready:
                        seen_ready.add(p["paper_hash"])
                        data = json.dumps(
                            {
                                "paper_id": Path(p["filename"]).stem,
                                "filename": p["filename"],
                                "n_teeth": p["n_teeth"],
                            }
                        )
                        yield f"event: paper_ready\ndata: {data}\n\n"

                # Progress update if anything is still ingesting
                ingesting = [p for p in papers if p["status"] == "ingesting"]
                if ingesting:
                    data = json.dumps(
                        {
                            "ingesting": [
                                {
                                    "filename": p["filename"],
                                    "n_done": p["n_done"],
                                    "n_teeth": p["n_teeth"],
                                }
                                for p in ingesting
                            ]
                        }
                    )
                    yield f"event: ingest_progress\ndata: {data}\n\n"

                # Heartbeat so the browser connection stays alive
                yield ": heartbeat\n\n"
                await asyncio.sleep(3)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


# Default app instance (reads env)

app = create_app(
    queue_path=os.getenv("REVIEW_QUEUE_PATH", "review_queue.csv"),
    db_path=os.getenv("QUEUE_DB_PATH", "queue.db"),
    data_dir=os.getenv("REVIEW_DATA_DIR", "review_data"),
    occ_csv=os.getenv("OCCURRENCES_CSV") or os.getenv("OCCURRENCES_CSV_PATH"),
)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "shark_teeth.review_app.server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
