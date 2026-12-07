"""Tests the orchestration in pdf_ingestion with every PDF, Gemini and OCR call mocked.

The tests check the right helpers are called, that rows are written
to the queue with the expected meta_* fields, and that the checkpoint
mechanism prevents double-processing.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np

from shark_teeth.gemini_client import GeminiClient
from shark_teeth.review_queue import ReviewQueue
from shark_teeth.schema import ReviewRow
from shark_teeth.vision_cache import VisionCache
from shark_teeth.pdf_ingestion import (
    _find_captions_from_text,
    _merge_view_duplicates,
    classify_and_pair,
    detect_scanned,
    ingest_paper,
)


def _fake_client(classify_return=None, extract_return=None) -> GeminiClient:
    """GeminiClient whose generate_json_with_images and generate_json return mocked data."""
    client = MagicMock(spec=GeminiClient)
    client.dry_run = False

    classify_return = classify_return or {
        "paired_index": 1,
        "is_tooth": True,
        "sub_panels": [{"label": "3A", "view": "labial", "bbox": [0, 0, 1000, 1000]}],
        "drawing_only": False,
        "contrast": "high",
        "suitable": True,
        "confidence": "high",
        "notes": "",
    }
    client.generate_json_with_images.return_value = classify_return

    extract_return = extract_return or [
        {
            "Species": "Carcharias taurus",
            "Reference": "Smith 2001",
            "Figure": "3A",
            "confidence": {},
        }
    ]
    client.generate_json.return_value = extract_return
    return client


def _fake_doc(
    n_pages=2,
    text_per_page="Fig. 1. A–C. Teeth of Carcharias taurus. Scale bar 10 mm.",
    images_per_page=1,
):
    """Minimal fitz.Document-like mock."""
    doc = MagicMock()
    doc.__len__ = MagicMock(return_value=n_pages)

    pages = []
    for i in range(n_pages):
        page = MagicMock()
        page.number = i
        page.get_text.return_value = text_per_page
        # Simulate one image per page
        if images_per_page > 0:
            page.get_images.return_value = [
                (100 + i * 10, 0, 0, 200, 200, "DeviceRGB", "", f"img{i}", "jpeg")
            ]
        else:
            page.get_images.return_value = []
        pages.append(page)

    doc.__getitem__ = MagicMock(side_effect=lambda idx: pages[idx])
    doc.__iter__ = MagicMock(return_value=iter(pages))
    return doc


def _fake_extract_image(xref: int) -> dict:
    """Return a tiny synthetic JPEG-like bytes block."""
    import cv2

    img = np.full((50, 50, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    return {
        "image": buf.tobytes(),
        "ext": "jpeg",
        "width": 50,
        "height": 50,
    }


# detect_scanned


class TestDetectScanned:
    def test_text_pdf_not_scanned(self):
        doc = MagicMock()
        doc.__len__ = MagicMock(return_value=3)
        pages = []
        for _ in range(3):
            p = MagicMock()
            p.get_text.return_value = "A " * 200  # plenty of text
            pages.append(p)
        doc.__getitem__ = MagicMock(side_effect=lambda i: pages[i])
        assert not detect_scanned(doc)

    def test_scanned_pdf_detected(self):
        doc = MagicMock()
        doc.__len__ = MagicMock(return_value=3)
        pages = []
        for _ in range(3):
            p = MagicMock()
            p.get_text.return_value = ""  # no text
            pages.append(p)
        doc.__getitem__ = MagicMock(side_effect=lambda i: pages[i])
        assert detect_scanned(doc)


# Caption extraction from plain text


class TestFindCaptionsFromText:
    def test_fig_caption_extracted(self):
        text = "Some intro.\nFig. 1. Teeth of Carcharias taurus, labial view. Scale bar 5 mm.\nMore text."
        caps = _find_captions_from_text(text)
        assert len(caps) == 1
        assert "Fig. 1" in caps[0]["label"]

    def test_plate_caption_extracted(self):
        text = "Introduction text.\nPlate 2. Fossil shark teeth from the Eocene formation.\nConclusion."
        caps = _find_captions_from_text(text)
        assert len(caps) == 1
        assert "Plate 2" in caps[0]["label"]

    def test_short_lines_ignored(self):
        text = "Fig. 1.\nFig. 2. A complete tooth of species X showing labial view, scale bar 10 mm."
        caps = _find_captions_from_text(text)
        # Short "Fig. 1." line is under 30 chars -> skipped
        assert len(caps) == 1

    def test_plate_renumbering_both_captured(self):
        """Two 'Plate 1' captions (different sections) should both be captured."""
        text = (
            "Plate 1. Anterior teeth from locality A, labial view, scale 5 mm.\n"
            "Discussion text.\n"
            "Plate 1. Posterior teeth from locality B, lingual view, scale 5 mm.\n"
        )
        caps = _find_captions_from_text(text)
        assert len(caps) == 2
        # Both use index 0 and 1, independent processing
        assert caps[0]["index"] == 0
        assert caps[1]["index"] == 1


# classify_and_pair


class TestClassifyAndPair:
    def _make_images(self, n=2):
        import cv2

        imgs = []
        for i in range(n):
            img = np.full((50, 50, 3), i * 50, dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", img)
            imgs.append(
                {
                    "xref": 100 + i,
                    "bytes": buf.tobytes(),
                    "mime": "image/jpeg",
                }
            )
        return imgs

    def test_cache_hit_skips_api(self, tmp_path):
        cache = VisionCache(tmp_path / "cache.db")
        images = self._make_images(1)
        cap = {"index": 0, "label": "Fig. 1", "text": "Fig. 1 teeth.", "page": 2}

        from shark_teeth.vision_cache import compound_hash
        from shark_teeth.pdf_ingestion import _CP_VERSION

        img_parts = [img["bytes"] for img in sorted(images, key=lambda x: x["xref"])]
        key = compound_hash(*img_parts, cap["label"].encode(), _CP_VERSION.encode())
        cached_result = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "labial",
            "drawing_only": False,
            "completeness": "high",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "cached",
        }
        cache.put(key, "classify_pair", cached_result)

        client = MagicMock(spec=GeminiClient)
        result = classify_and_pair(images, cap, client, cache)
        client.generate_json_with_images.assert_not_called()
        assert result["paired_index"] == 1

    def test_api_called_on_miss(self, tmp_path):
        cache = VisionCache(tmp_path / "cache.db")
        images = self._make_images(2)
        cap = {"index": 0, "label": "Fig. 2", "text": "Fig. 2 teeth.", "page": 3}

        client = MagicMock(spec=GeminiClient)
        client.generate_json_with_images.return_value = {
            "paired_index": 2,
            "is_tooth": True,
            "view": "lingual",
            "drawing_only": False,
            "completeness": "medium",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "",
        }

        result = classify_and_pair(images, cap, client, cache)
        client.generate_json_with_images.assert_called_once()
        assert result["paired_index"] == 2
        assert result["view"] == "lingual"

    def test_result_cached_after_api_call(self, tmp_path):
        cache = VisionCache(tmp_path / "cache.db")
        images = self._make_images(1)
        cap = {"index": 0, "label": "Fig. 3", "text": "Fig. 3 a tooth.", "page": 1}

        client = MagicMock(spec=GeminiClient)
        client.generate_json_with_images.return_value = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "labial",
            "drawing_only": False,
            "completeness": "high",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "",
        }

        classify_and_pair(images, cap, client, cache)
        # Second call should not hit API
        classify_and_pair(images, cap, client, cache)
        assert client.generate_json_with_images.call_count == 1

    def test_malformed_response_returns_defaults(self, tmp_path):
        cache = VisionCache(tmp_path / "cache.db")
        images = self._make_images(1)
        cap = {"index": 0, "label": "Fig. 4", "text": "Fig. 4.", "page": 1}

        client = MagicMock(spec=GeminiClient)
        client.generate_json_with_images.return_value = ["unexpected", "list"]

        result = classify_and_pair(images, cap, client, cache)
        assert result["is_tooth"] is False
        assert result["paired_index"] is None


# ingest_paper orchestration


class TestIngestPaperOrchestration:
    """Tests for the full ingest_paper pipeline using mocked sub-components."""

    def _make_plate_bytes(self) -> bytes:
        import cv2

        img = np.full((200, 200, 3), 220, dtype=np.uint8)
        cv2.circle(img, (100, 100), 60, 0, -1)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()

    def test_non_tooth_figure_filtered(self, tmp_path):
        """When classify_and_pair says is_tooth=False, no rows should be written."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client(
            classify_return={
                "paired_index": 1,
                "is_tooth": False,
                "view": "unclear",
                "drawing_only": False,
                "completeness": "low",
                "contrast": "low",
                "suitable": False,
                "confidence": "high",
                "notes": "this is a map",
            }
        )
        doc = _fake_doc(n_pages=1)
        doc.extract_image = _fake_extract_image
        cache = VisionCache(tmp_path / "cache.db")

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch("shark_teeth.pdf_ingestion.classify_and_pair") as mock_cp,
        ):
            mock_epi.return_value = [
                {
                    "path": str(tmp_path / "fig.jpg"),
                    "xref": 100,
                    "page": 1,
                    "width": 200,
                    "height": 200,
                    "bytes": self._make_plate_bytes(),
                    "mime": "image/jpeg",
                }
            ]
            mock_cp.return_value = {
                "paired_index": 1,
                "is_tooth": False,
                "view": "unclear",
                "drawing_only": False,
                "completeness": "low",
                "contrast": "low",
                "suitable": False,
                "confidence": "high",
                "notes": "map figure",
            }

            result = ingest_paper(
                "fake.pdf",
                queue,
                client,
                tmp_path / "out",
                cache=cache,
                _doc=doc,
            )

        assert len(result.rows) == 0
        assert result.n_skipped == 1
        assert len(queue.read_all()) == 0

    def test_line_drawing_kept_and_flagged(self, tmp_path):
        """A figure classified as drawing_only=True is NO LONGER auto-excluded (the
        classifier misfires on real photos). It is kept, cropped, and flagged for
        supervisor review so the reviewer can exclude genuine drawings by hand."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        doc = _fake_doc(n_pages=1)
        cache = VisionCache(tmp_path / "cache.db")
        plate_bytes = self._make_plate_bytes()

        classify_result = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "labial",
            "drawing_only": True,  # ← line drawing
            "completeness": "high",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "",
        }
        meta_row = ReviewRow(
            Tooth_ID=865,
            Species="Carcharias taurus",
            Reference="Smith 2001",
            Figure="3A",
        )

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch(
                "shark_teeth.pdf_ingestion.classify_and_pair",
                return_value=classify_result,
            ),
            patch(
                "shark_teeth.pdf_ingestion.extract_from_caption",
                return_value=[meta_row],
            ),
            patch("shark_teeth.pdf_ingestion._crop_and_orient") as mock_co,
        ):
            mock_epi.return_value = [
                {
                    "path": str(tmp_path / "fig.jpg"),
                    "xref": 100,
                    "page": 1,
                    "width": 200,
                    "height": 200,
                    "bytes": plate_bytes,
                    "mime": "image/jpeg",
                }
            ]
            mock_co.return_value = {
                "meta_crop_path": None,
                "meta_overlay_path": None,
                "meta_crop_bbox": None,
                "meta_crop_confidence": "low",
                "meta_crop_needs_manual": True,
                "meta_proposed_rotation_deg": 0.0,
                "meta_proposed_mirror": False,
                "meta_condition": None,
                "meta_condition_needs_review": False,
                "_needs_sup_crop": False,
                "_needs_sup_orientation": False,
                "_orientation_reason": [],
            }

            result = ingest_paper(
                "fake.pdf",
                queue,
                client,
                tmp_path / "out",
                cache=cache,
                _doc=doc,
            )

        assert len(result.rows) == 1
        row = result.rows[0]
        assert row.meta_drawing_only is True
        assert row.meta_excluded is False  # kept, not auto-excluded
        assert row.meta_needs_supervisor is True  # flagged for manual review
        assert "line drawing" in (row.meta_supervisor_reason or "")
        assert result.n_supervisor == 1

    def test_scanned_pdf_calls_tesseract(self, tmp_path):
        """A PDF with no text should trigger the OCR path."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        cache = VisionCache(tmp_path / "cache.db")

        # Doc with empty pages -> detect_scanned returns True
        doc = _fake_doc(n_pages=2, text_per_page="")
        doc.__len__ = MagicMock(return_value=2)

        with (
            patch("shark_teeth.pdf_ingestion.detect_scanned", return_value=True),
            patch(
                "shark_teeth.pdf_ingestion._tesseract_page",
                return_value=("Fig. 1. Carcharias taurus labial view, scale bar 5 mm."),
            ) as mock_tess,
            patch("shark_teeth.pdf_ingestion.extract_page_images", return_value=[]),
            patch("shark_teeth.pdf_ingestion.classify_and_pair") as mock_cp,
        ):
            mock_cp.return_value = {"is_tooth": False, "paired_index": None}

            ingest_paper(
                "fake.pdf", queue, client, tmp_path / "out", cache=cache, _doc=doc
            )

        mock_tess.assert_called()

    def test_caption_pairing_multi_panel_plate(self, tmp_path):
        """A multi-panel plate caption should produce one row per sub-figure."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        doc = _fake_doc(n_pages=1)
        cache = VisionCache(tmp_path / "cache.db")
        plate_bytes = self._make_plate_bytes()

        classify_result = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "multiple",
            "drawing_only": False,
            "completeness": "high",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "multi-panel plate",
        }
        # Simulate a caption producing 3 sub-figure rows
        sub_rows = [
            ReviewRow(
                Tooth_ID=865,
                Species="Carcharias taurus",
                Reference="Smith 2001",
                Figure="3A",
            ),
            ReviewRow(
                Tooth_ID=866,
                Species="Carcharias taurus",
                Reference="Smith 2001",
                Figure="3B",
            ),
            ReviewRow(
                Tooth_ID=867,
                Species="Carcharias taurus",
                Reference="Smith 2001",
                Figure="3C",
            ),
        ]

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch(
                "shark_teeth.pdf_ingestion.classify_and_pair",
                return_value=classify_result,
            ),
            patch(
                "shark_teeth.pdf_ingestion.extract_from_caption", return_value=sub_rows
            ),
            patch("shark_teeth.pdf_ingestion._crop_and_orient") as mock_co,
        ):
            mock_epi.return_value = [
                {
                    "path": str(tmp_path / "fig.jpg"),
                    "xref": 100,
                    "page": 1,
                    "width": 200,
                    "height": 200,
                    "bytes": plate_bytes,
                    "mime": "image/jpeg",
                }
            ]
            mock_co.return_value = {
                "meta_crop_path": None,
                "meta_overlay_path": None,
                "meta_crop_bbox": None,
                "meta_crop_confidence": "high",
                "meta_crop_needs_manual": False,
                "meta_proposed_rotation_deg": 0.0,
                "meta_proposed_mirror": False,
                "meta_condition": "complete",
                "meta_condition_needs_review": False,
                "_needs_sup_crop": False,
                "_needs_sup_orientation": False,
                "_orientation_reason": [],
            }

            result = ingest_paper(
                "fake.pdf", queue, client, tmp_path / "out", cache=cache, _doc=doc
            )

        assert len(result.rows) == 3
        assert {r.Figure for r in result.rows} == {"3A", "3B", "3C"}

    def test_checkpoint_skips_processed_captions(self, tmp_path):
        """If the cache marks a caption done, ingest_paper must skip it."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        doc = _fake_doc(n_pages=1)
        cache = VisionCache(tmp_path / "cache.db")

        # Pre-mark caption 0 as done
        cache.mark_caption_done("fake.pdf", 0, [865])

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch("shark_teeth.pdf_ingestion.classify_and_pair") as mock_cp,
        ):
            mock_epi.return_value = []
            mock_cp.return_value = {"is_tooth": False, "paired_index": None}

            result = ingest_paper(
                "fake.pdf", queue, client, tmp_path / "out", cache=cache, _doc=doc
            )

        # classify_and_pair should never have been called
        mock_cp.assert_not_called()
        assert len(result.rows) == 0

    def test_partial_write_per_caption(self, tmp_path):
        """Rows are written to the queue after each caption (not all at end)."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        doc = _fake_doc(n_pages=1)
        cache = VisionCache(tmp_path / "cache.db")
        plate_bytes = self._make_plate_bytes()

        classify_result = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "labial",
            "drawing_only": False,
            "completeness": "high",
            "contrast": "high",
            "suitable": True,
            "confidence": "high",
            "notes": "",
        }
        rows_written = []

        original_append_many = ReviewQueue.append_many

        def tracking_append_many(self_q, rows, paper_hash=None):
            rows_written.extend(rows)
            original_append_many(self_q, rows, paper_hash=paper_hash)

        meta_row = ReviewRow(
            Tooth_ID=865, Species="C. taurus", Reference="S 2001", Figure="1A"
        )

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch(
                "shark_teeth.pdf_ingestion.classify_and_pair",
                return_value=classify_result,
            ),
            patch(
                "shark_teeth.pdf_ingestion.extract_from_caption",
                return_value=[meta_row],
            ),
            patch("shark_teeth.pdf_ingestion._crop_and_orient") as mock_co,
            patch.object(ReviewQueue, "append_many", tracking_append_many),
        ):
            mock_epi.return_value = [
                {
                    "path": str(tmp_path / "fig.jpg"),
                    "xref": 100,
                    "page": 1,
                    "width": 200,
                    "height": 200,
                    "bytes": plate_bytes,
                    "mime": "image/jpeg",
                }
            ]
            mock_co.return_value = {
                "meta_crop_path": None,
                "meta_overlay_path": None,
                "meta_crop_bbox": None,
                "meta_crop_confidence": "high",
                "meta_crop_needs_manual": False,
                "meta_proposed_rotation_deg": 0.0,
                "meta_proposed_mirror": False,
                "meta_condition": None,
                "meta_condition_needs_review": False,
                "_needs_sup_crop": False,
                "_needs_sup_orientation": False,
                "_orientation_reason": [],
            }
            ingest_paper(
                "fake.pdf", queue, client, tmp_path / "out", cache=cache, _doc=doc
            )

        assert len(rows_written) >= 1

    def test_occlusal_view_sets_needs_supervisor(self, tmp_path):
        """An occlusal-view tooth must be flagged needs_supervisor."""
        queue = ReviewQueue(tmp_path / "q.csv")
        client = _fake_client()
        doc = _fake_doc(n_pages=1)
        cache = VisionCache(tmp_path / "cache.db")
        plate_bytes = self._make_plate_bytes()

        classify_result = {
            "paired_index": 1,
            "is_tooth": True,
            "view": "occlusal",
            "drawing_only": False,
            "completeness": "high",
            "contrast": "high",
            "suitable": False,
            "confidence": "high",
            "notes": "",
        }
        meta_row = ReviewRow(
            Tooth_ID=865, Species="C. taurus", Reference="S 2001", Figure="1A"
        )

        with (
            patch("shark_teeth.pdf_ingestion.extract_page_images") as mock_epi,
            patch(
                "shark_teeth.pdf_ingestion.classify_and_pair",
                return_value=classify_result,
            ),
            patch(
                "shark_teeth.pdf_ingestion.extract_from_caption",
                return_value=[meta_row],
            ),
            patch("shark_teeth.pdf_ingestion._crop_and_orient") as mock_co,
        ):
            mock_epi.return_value = [
                {
                    "path": str(tmp_path / "fig.jpg"),
                    "xref": 100,
                    "page": 1,
                    "width": 200,
                    "height": 200,
                    "bytes": plate_bytes,
                    "mime": "image/jpeg",
                }
            ]
            mock_co.return_value = {
                "meta_crop_path": None,
                "meta_overlay_path": None,
                "meta_crop_bbox": None,
                "meta_crop_confidence": "high",
                "meta_crop_needs_manual": False,
                "meta_proposed_rotation_deg": 0.0,
                "meta_proposed_mirror": False,
                "meta_condition": None,
                "meta_condition_needs_review": False,
                "_needs_sup_crop": False,
                "_needs_sup_orientation": False,
                "_orientation_reason": [],
            }
            result = ingest_paper(
                "fake.pdf", queue, client, tmp_path / "out", cache=cache, _doc=doc
            )

        assert result.rows[0].meta_needs_supervisor is True
        assert "occlusal" in (result.rows[0].meta_supervisor_reason or "")


# _merge_view_duplicates


class TestMergeViewDuplicates:
    """Guards the associated-set regression: an 'associated tooth set' figure
    gives ONE shared catalogue number for SEVERAL distinct teeth. Keying the
    merge on Specimen+Species alone collapsed all of them into one row and
    silently dropped the rest (Hamm & Shimada 2002 Fig. 1 lost 4 of 5 teeth).
    """

    def test_associated_set_distinct_panels_not_merged(self):
        # Five distinct teeth of one associated set (FHSM VP-13961), each its
        # own single-letter panel, must stay five rows.
        rows = [
            ReviewRow(
                Tooth_ID=1,
                Species="Scapanorhynchus raphiodon",
                Specimen="FHSM VP-13961",
                Position="anterior",
                Figure="A",
            ),
            ReviewRow(
                Tooth_ID=2,
                Species="Scapanorhynchus raphiodon",
                Specimen="FHSM VP-13961",
                Position="anterior",
                Figure="B",
            ),
            ReviewRow(
                Tooth_ID=3,
                Species="Scapanorhynchus raphiodon",
                Specimen="FHSM VP-13961",
                Position="anterior",
                Figure="C",
            ),
            ReviewRow(
                Tooth_ID=4,
                Species="Scapanorhynchus raphiodon",
                Specimen="FHSM VP-13961",
                Position="lateral",
                Figure="D",
            ),
            ReviewRow(
                Tooth_ID=5,
                Species="Scapanorhynchus raphiodon",
                Specimen="FHSM VP-13961",
                Position="lateral",
                Figure="E",
            ),
        ]
        merged = _merge_view_duplicates(rows)
        assert len(merged) == 5
        assert {r.Figure for r in merged} == {"A", "B", "C", "D", "E"}

    def test_single_tooth_many_views_stays_one_row(self):
        # The extractor already collapses one tooth's many views into a single
        # object with a multi-letter Figure, merge must leave it untouched.
        rows = [
            ReviewRow(
                Tooth_ID=1,
                Species="Cretalamna sp.",
                Specimen="COLL 12",
                Position="anterior",
                Figure="A, B, C, D",
            ),
        ]
        merged = _merge_view_duplicates(rows)
        assert len(merged) == 1
        assert merged[0].Figure == "A, B, C, D"

    def test_true_duplicate_same_specimen_and_figure_merged(self):
        # A genuine extraction duplicate (same Specimen AND same Figure) still
        # collapses to one row.
        rows = [
            ReviewRow(
                Tooth_ID=1,
                Species="Cretalamna sp.",
                Specimen="COLL 12",
                Position="anterior",
                Figure="A",
            ),
            ReviewRow(
                Tooth_ID=2,
                Species="Cretalamna sp.",
                Specimen="COLL 12",
                Position="anterior",
                Figure="A",
            ),
        ]
        merged = _merge_view_duplicates(rows)
        assert len(merged) == 1
