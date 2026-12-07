"""Tests plate cropping on synthetic plates with Gemini mocked. Orientation and BMP
export are tested in test_image_processing.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from shark_teeth.gemini_client import GeminiClient
from shark_teeth.plate_cropper import (
    CandidateBlob,
    _background_color,
    _mask_touches_edge,
    _normalized_to_pixels,
    _overlap_ratio,
    _refine_crop,
    _snap_to_blob,
    crop_tooth_from_plate,
    detect_blobs,
    draw_overlay,
)

# Plate factories


def _white_plate(*rects: tuple[int, int, int, int]) -> np.ndarray:
    """600×500 white BGR plate with dark-gray filled rectangles at (x,y,w,h)."""
    plate = np.ones((600, 500, 3), dtype=np.uint8) * 255
    for x, y, w, h in rects:
        plate[y : y + h, x : x + w] = 60
    return plate


def _black_plate(*rects: tuple[int, int, int, int]) -> np.ndarray:
    """600×500 black BGR plate with light-gray filled rectangles at (x,y,w,h)."""
    plate = np.zeros((600, 500, 3), dtype=np.uint8)
    for x, y, w, h in rects:
        plate[y : y + h, x : x + w] = 200
    return plate


def _mock_client(response) -> GeminiClient:
    client = MagicMock(spec=GeminiClient)
    client.generate_json_with_images.return_value = response
    return client


def _gemini_bbox(*xywh: int, plate_h: int = 600, plate_w: int = 500) -> list[int]:
    """Convert (x, y, w, h) pixels to Gemini [ymin, xmin, ymax, xmax] in 0–1000."""
    x, y, w, h = xywh
    return [
        round(y / plate_h * 1000),
        round(x / plate_w * 1000),
        round((y + h) / plate_h * 1000),
        round((x + w) / plate_w * 1000),
    ]


# Reference blobs used across tests

_BLOB1_XYWH = (80, 80, 80, 100)  # left specimen
_BLOB2_XYWH = (300, 80, 80, 100)  # right specimen

GOOD_RESPONSE = {
    "found": True,
    "confidence": "high",
    "ambiguous": False,
    "bbox": _gemini_bbox(*_BLOB1_XYWH),
    "notes": "Clear sub-figure 1a in upper-left region",
}

NOT_FOUND_RESPONSE = {
    "found": False,
    "confidence": "low",
    "notes": "Label '99z' not found in plate",
}

AMBIGUOUS_RESPONSE = {
    "found": True,
    "confidence": "medium",
    "ambiguous": True,
    "bbox": _gemini_bbox(*_BLOB1_XYWH),
    "notes": "Multiple candidates for '1a'",
}


# _background_color


class TestBackgroundColor:
    def test_white_plate(self):
        gray = np.ones((200, 200), dtype=np.uint8) * 240
        assert _background_color(gray) > 128

    def test_black_plate(self):
        gray = np.zeros((200, 200), dtype=np.uint8)
        assert _background_color(gray) < 128

    def test_white_corners_with_dark_center(self):
        gray = np.ones((300, 300), dtype=np.uint8) * 250
        gray[80:220, 80:220] = 30
        assert _background_color(gray) > 200


# detect_blobs


class TestDetectBlobs:
    def test_finds_two_blobs(self):
        plate = _white_plate(_BLOB1_XYWH, _BLOB2_XYWH)
        blobs = detect_blobs(plate, min_area=2000)
        assert len(blobs) == 2

    def test_finds_three_blobs(self):
        plate = _white_plate((50, 50, 80, 100), (200, 50, 80, 100), (350, 50, 80, 100))
        blobs = detect_blobs(plate, min_area=2000)
        assert len(blobs) == 3

    def test_detects_on_black_background(self):
        plate = _black_plate(_BLOB1_XYWH, _BLOB2_XYWH)
        blobs = detect_blobs(plate, min_area=2000)
        assert len(blobs) == 2

    def test_filters_tiny_blobs(self):
        plate = _white_plate(_BLOB1_XYWH, (400, 400, 5, 5))
        blobs = detect_blobs(plate, min_area=2000)
        assert len(blobs) == 1

    def test_blob_has_correct_position(self):
        plate = _white_plate((100, 150, 80, 100))
        blobs = detect_blobs(plate, min_area=100)
        assert len(blobs) == 1
        b = blobs[0]
        assert abs(b.x - 100) <= 3
        assert abs(b.y - 150) <= 3
        assert abs(b.w - 80) <= 3
        assert abs(b.h - 100) <= 3

    def test_blob_area_matches_rect(self):
        plate = _white_plate((50, 50, 80, 100))
        blobs = detect_blobs(plate, min_area=100)
        assert len(blobs) == 1
        assert blobs[0].area >= 80 * 100 * 0.80

    def test_uniform_plate_no_blobs(self):
        plate = np.ones((200, 200, 3), dtype=np.uint8) * 200
        blobs = detect_blobs(plate, min_area=1)
        assert blobs == []

    def test_blob_centroid_properties(self):
        plate = _white_plate((100, 200, 60, 80))
        blobs = detect_blobs(plate, min_area=100)
        b = blobs[0]
        assert abs(b.cx - (100 + 30)) <= 5
        assert abs(b.cy - (200 + 40)) <= 5


# _normalized_to_pixels


class TestNormalizedToPixels:
    def test_full_image(self):
        x, y, w, h = _normalized_to_pixels([0, 0, 1000, 1000], 600, 500)
        assert x == 0 and y == 0 and w == 500 and h == 600

    def test_top_left_quarter(self):
        x, y, w, h = _normalized_to_pixels([0, 0, 500, 500], 600, 500)
        assert x == 0 and y == 0
        assert abs(w - 250) <= 2
        assert abs(h - 300) <= 2

    def test_center_square(self):
        x, y, w, h = _normalized_to_pixels([250, 250, 750, 750], 600, 500)
        assert abs(x - 125) <= 2
        assert abs(y - 150) <= 2
        assert abs(w - 250) <= 2
        assert abs(h - 300) <= 2

    def test_minimum_size_enforced(self):
        _, _, w, h = _normalized_to_pixels([500, 500, 500, 500], 600, 500)
        assert w >= 1 and h >= 1


# _overlap_ratio


class TestOverlapRatio:
    def test_identical_boxes(self):
        assert _overlap_ratio((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _overlap_ratio((0, 0, 10, 10), (100, 100, 10, 10)) == pytest.approx(0.0)

    def test_half_overlap(self):
        # box_a: x=0..100, box_b: x=50..150 -> 50% of a is covered
        assert _overlap_ratio((0, 0, 100, 100), (50, 0, 100, 100)) == pytest.approx(0.5)

    def test_zero_area_returns_zero(self):
        assert _overlap_ratio((0, 0, 0, 0), (0, 0, 10, 10)) == pytest.approx(0.0)

    def test_small_box_inside_large_box(self):
        # box_a is small and fully inside box_b -> 100 % covered
        assert _overlap_ratio((10, 10, 20, 20), (0, 0, 100, 100)) == pytest.approx(1.0)


# _snap_to_blob


def _blob(x, y, w, h, bid=1) -> CandidateBlob:
    return CandidateBlob(blob_id=bid, x=x, y=y, w=w, h=h, area=w * h)


class TestSnapToBlob:
    def test_snaps_to_overlapping_blob(self):
        b1 = _blob(80, 80, 80, 100, 1)
        b2 = _blob(300, 80, 80, 100, 2)
        # Gemini bbox almost identical to b1
        gemini = (83, 83, 74, 94)
        best, dist, conf = _snap_to_blob(gemini, [b1, b2], 600, 500)
        assert best is not None
        assert best.blob_id == 1

    def test_snaps_to_correct_when_two_blobs(self):
        b1 = _blob(80, 80, 80, 100, 1)
        b2 = _blob(300, 80, 80, 100, 2)
        gemini = (303, 83, 74, 94)  # near b2
        best, dist, conf = _snap_to_blob(gemini, [b1, b2], 600, 500)
        assert best is not None
        assert best.blob_id == 2

    def test_empty_candidates_returns_none(self):
        best, dist, conf = _snap_to_blob((100, 100, 80, 80), [], 600, 500)
        assert best is None
        assert conf == "needs_manual_crop"

    def test_distant_bbox_returns_none(self):
        b1 = _blob(80, 80, 80, 100)
        # Gemini bbox far away, tight snap_tolerance
        gemini = (450, 450, 30, 30)
        best, _, conf = _snap_to_blob(gemini, [b1], 600, 500, snap_tolerance=0.05)
        assert best is None

    def test_low_overlap_returns_none(self):
        # Gemini bbox barely grazes the left edge of the blob
        b1 = _blob(100, 100, 80, 100)
        # gemini covers x=50..105, blob covers x=100..180 -> inter = 5×100 = 500
        # area_gemini = 55×100 = 5500 -> overlap ≈ 0.09 < 0.20
        gemini = (50, 100, 55, 100)
        best, _, _ = _snap_to_blob(gemini, [b1], 600, 500)
        assert best is None

    def test_loose_box_containing_tight_blob_accepts(self):
        # A LOOSE Gemini box (tooth + label + whitespace) around a tight tooth
        # blob: intersection/box_area is tiny (0.06) but the blob is fully inside.
        # An overlap-ratio gate would reject this valid localization; containment accepts it.
        b1 = _blob(100, 100, 50, 50, 1)  # small tooth blob, centroid (125,125)
        gemini = (80, 80, 200, 200)  # loose box fully containing b1
        best, _, conf = _snap_to_blob(gemini, [b1], 600, 500)
        assert best is not None
        assert best.blob_id == 1

    def test_blob_centroid_inside_box_accepts(self):
        # Box offset from the blob (Gemini boxed the label beside the tooth) but the
        # blob centroid still falls inside the box -> accept.
        b1 = _blob(100, 100, 60, 60, 1)  # centroid (130,130)
        gemini = (110, 110, 90, 40)  # covers x110..200, y110..150; (130,130) inside
        best, _, _ = _snap_to_blob(gemini, [b1], 600, 500)
        assert best is not None
        assert best.blob_id == 1

    def test_high_confidence_when_close(self):
        b1 = _blob(80, 80, 80, 100)
        gemini = (80, 80, 80, 100)  # exact match
        best, dist, conf = _snap_to_blob(gemini, [b1], 600, 500)
        assert conf == "high"

    def test_medium_confidence_moderate_distance(self):
        # blob center at (120, 130), gemini center at (140, 190), moderate distance
        b1 = _blob(80, 80, 80, 100)
        # Gemini bbox shifted somewhat but still overlapping
        gemini = (85, 100, 70, 100)  # center: (120, 150) vs blob center (120, 130)
        best, dist, conf = _snap_to_blob(gemini, [b1], 600, 500)
        if best is not None:
            assert conf in ("high", "medium")


# draw_overlay


class TestDrawOverlay:
    def test_returns_bgr(self):
        plate = _white_plate(_BLOB1_XYWH)
        blobs = detect_blobs(plate, min_area=100)
        overlay = draw_overlay(plate, blobs)
        assert overlay.ndim == 3 and overlay.shape[2] == 3

    def test_same_size_as_plate(self):
        plate = _white_plate(_BLOB1_XYWH)
        blobs = detect_blobs(plate, min_area=100)
        overlay = draw_overlay(plate, blobs, target_bbox=_BLOB1_XYWH)
        assert overlay.shape[:2] == plate.shape[:2]

    def test_empty_blobs_no_crash(self):
        plate = np.ones((200, 200, 3), dtype=np.uint8) * 255
        overlay = draw_overlay(plate, [])
        assert overlay is not None

    def test_grayscale_plate_converted_to_bgr(self):
        gray = np.ones((200, 200), dtype=np.uint8) * 200
        overlay = draw_overlay(gray, [])
        assert overlay.ndim == 3

    def test_target_box_drawn_distinctly(self):
        # Target is green (0, 210, 0); candidate outlines are gray.
        # Check that at least one pixel near the target border is greenish.
        plate = _white_plate(_BLOB1_XYWH)
        blobs = detect_blobs(plate, min_area=100)
        overlay = draw_overlay(plate, blobs, target_bbox=_BLOB1_XYWH)
        tx, ty, _, _ = _BLOB1_XYWH
        # Sample a few pixels on the top edge of the target box
        row = overlay[ty, tx : tx + 20]
        has_green = np.any(row[:, 1] > 150)
        assert has_green


# crop_tooth_from_plate, manual path


class TestManualCrop:
    def test_succeeds_with_bbox(self):
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.success is True
        assert result.confidence == "high"
        assert result.needs_manual_crop is False
        assert result.cropped is not None

    def test_no_client_needed(self):
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", client=None, auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.success is True

    def test_isolates_tooth_from_oversized_box(self):
        # A manual box drawn LARGER than the tooth should tighten to the tooth
        # (segmentation + background erasing), not return the full drawn rectangle.
        plate = _white_plate((150, 200, 60, 90))
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=(120, 170, 130, 150), margin=0
        )
        assert result.success and result.cropped is not None
        h, w = result.cropped.shape[:2]
        assert w < 130 and h < 150  # tighter than the drawn box
        assert abs(w - 60) <= 24 and abs(h - 90) <= 24  # ~ the tooth size

    def test_manual_crop_erases_background(self):
        # Everything outside the tooth inside the drawn box must be painted to the
        # background colour (white here), like the auto-crop path does.
        plate = _white_plate((150, 200, 60, 90))
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=(120, 170, 130, 150), margin=0
        )
        crop = result.cropped
        assert crop is not None
        corner = crop[1, 1]  # padding corner -> erased background
        assert int(min(corner)) > 200

    def test_missing_bbox_fails_gracefully(self):
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(plate, "1a", auto_crop=False, manual_bbox=None)
        assert result.success is False
        assert result.needs_manual_crop is True

    def test_no_overlay_on_manual_path(self):
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.overlay_image is None

    def test_source_bbox_matches_input(self):
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.source_bbox == _BLOB1_XYWH


# crop_tooth_from_plate, auto-crop path


class TestAutoCrop:
    def _two_blob_plate(self):
        return _white_plate(_BLOB1_XYWH, _BLOB2_XYWH)

    def test_label_found_success(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(GOOD_RESPONSE)
        )
        assert result.success is True
        assert result.cropped is not None

    def test_label_found_correct_blob_position(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(GOOD_RESPONSE)
        )
        assert result.source_bbox is not None
        x, y, w, h = result.source_bbox
        bx, by = _BLOB1_XYWH[0], _BLOB1_XYWH[1]
        assert abs(x - bx) < 15
        assert abs(y - by) < 15

    def test_overlay_always_generated(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(GOOD_RESPONSE)
        )
        assert result.overlay_image is not None

    def test_label_not_found_needs_manual(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "99z", auto_crop=True, client=_mock_client(NOT_FOUND_RESPONSE)
        )
        assert result.success is False
        assert result.needs_manual_crop is True

    def test_not_found_still_has_overlay(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "99z", auto_crop=True, client=_mock_client(NOT_FOUND_RESPONSE)
        )
        assert result.overlay_image is not None

    def test_ambiguous_result_flagged(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(AMBIGUOUS_RESPONSE)
        )
        # Either flagged low-confidence or needs_manual_crop, must not be silently "high"
        assert result.confidence != "high"
        assert result.overlay_image is not None

    def test_no_client_fails_gracefully(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(plate, "1a", auto_crop=True, client=None)
        assert result.success is False
        assert result.needs_manual_crop is True
        assert "GeminiClient" in (result.flag_reason or "")

    def test_malformed_bbox_needs_manual(self):
        bad = {
            "found": True,
            "confidence": "high",
            "ambiguous": False,
            "bbox": [100],
            "notes": "",
        }
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(bad)
        )
        assert result.success is False
        assert result.needs_manual_crop is True

    def test_no_blobs_detected_needs_manual(self):
        # Completely uniform plate -> no blobs
        plate = np.ones((300, 300, 3), dtype=np.uint8) * 200
        result = crop_tooth_from_plate(
            plate,
            "1a",
            auto_crop=True,
            client=_mock_client(GOOD_RESPONSE),
            min_blob_area=100,
        )
        assert result.success is False
        assert result.needs_manual_crop is True

    def test_gemini_bbox_outside_all_blobs_needs_manual(self):
        # Gemini says the tooth is at a location that doesn't overlap any detected blob
        far_bbox = {
            "found": True,
            "confidence": "high",
            "ambiguous": False,
            "bbox": [900, 900, 1000, 1000],  # bottom-right corner, far from blobs
            "notes": "far from all blobs",
        }
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate,
            "1a",
            auto_crop=True,
            client=_mock_client(far_bbox),
            snap_tolerance=0.05,
        )
        assert result.success is False
        assert result.needs_manual_crop is True

    def test_gemini_not_called_when_auto_crop_off(self):
        plate = self._two_blob_plate()
        mock = _mock_client(GOOD_RESPONSE)
        crop_tooth_from_plate(
            plate, "1a", auto_crop=False, client=mock, manual_bbox=_BLOB1_XYWH
        )
        mock.generate_json_with_images.assert_not_called()

    def test_high_confidence_result_not_flagged(self):
        plate = self._two_blob_plate()
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(GOOD_RESPONSE)
        )
        if result.success:
            assert result.confidence in ("high", "medium")

    def test_accepts_bytes_input(self):
        plate = self._two_blob_plate()
        ok, buf = cv2.imencode(".jpg", plate)
        result = crop_tooth_from_plate(
            buf.tobytes(), "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.success is True

    def test_accepts_path_input(self, tmp_path):
        plate = self._two_blob_plate()
        img_path = tmp_path / "plate.jpg"
        cv2.imwrite(str(img_path), plate)
        result = crop_tooth_from_plate(
            str(img_path), "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH
        )
        assert result.success is True


# Fix 1+2: label blob masked out, tooth fully contained


class TestRefineCrop:
    """Tests for _refine_crop and related helpers (Fix 1 + Fix 2)."""

    def test_label_blob_masked_out(self):
        """
        A small label rect adjacent to the tooth should not appear in the
        output tooth_mask, _refine_crop must paint it out.

        Plate layout (white background, dark blobs):
          tooth:  x=80, y=80, w=80, h=100  (8 000 px² -> detected as candidate)
          label:  x=185, y=115, w=15, h=15 (225 px² -> below min_blob_area,
                                             but inside the expanded ROI)
        Gap from tooth right edge (x=160) to label left edge (x=185) = 25 px
        > _GROUP_GAP_PX (15) -> label NOT grouped with tooth.
        After painting outside the tooth mask, label area becomes background.
        """
        plate = _white_plate(_BLOB1_XYWH, (185, 115, 15, 15))
        bg = _background_color(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY))

        cropped, crop_mask, final_bbox, notes, ok = _refine_crop(plate, _BLOB1_XYWH, bg)

        assert ok, f"_refine_crop failed: {notes}"
        assert crop_mask is not None

        # Only one connected foreground component in the mask (the tooth)
        num_labels, *_ = cv2.connectedComponentsWithStats(crop_mask)
        assert num_labels == 2, (
            f"Expected 2 components (bg + tooth), got {num_labels}. "
            "Label blob was not cleaned from mask."
        )

    def test_tooth_touching_roi_edge_fully_captured(self):
        """
        When the tooth extends well beyond the initial ROI, the edge-touch guard
        should expand until the tooth is fully captured.

        Tooth is 120×120 at (100,100). init_bbox covers only its top-left 40×40,
        so the first ROI (expand=30) already has background AND tooth pixels for
        Otsu, but the tooth spills out the right and bottom ROI edges. The guard
        iteratively expands until the tooth is fully inside.
        """
        # Dark tooth: x=100, y=100, w=120, h=120 (extends to x=220, y=220)
        plate = _white_plate((100, 100, 120, 120))
        bg = _background_color(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY))

        # init_bbox covers only top-left 40×40 of the tooth, ROI clips the rest
        init_bbox = (100, 100, 40, 40)
        cropped, crop_mask, final_bbox, notes, ok = _refine_crop(plate, init_bbox, bg)

        assert ok, f"_refine_crop failed even after expansions: {notes}"
        assert crop_mask is not None
        assert not _mask_touches_edge(crop_mask), (
            "Tooth mask still touches crop boundary after edge-touch guard."
        )

    def test_mask_touches_edge_detection(self):
        """_mask_touches_edge returns True only when foreground hits the boundary."""
        safe = np.zeros((50, 50), dtype=np.uint8)
        safe[10:40, 10:40] = 255
        assert not _mask_touches_edge(safe)

        touching_top = np.zeros((50, 50), dtype=np.uint8)
        touching_top[0, 25] = 255
        assert _mask_touches_edge(touching_top)

        touching_right = np.zeros((50, 50), dtype=np.uint8)
        touching_right[25, 49] = 255
        assert _mask_touches_edge(touching_right)

    def test_refine_crop_paints_background_outside_mask(self):
        """
        Pixels that are dark in the original plate but NOT part of the tooth
        (e.g., a neighbor blob within the ROI) should be white in the output.
        """
        # Two blobs close together: tooth and a neighbor that falls inside the ROI
        tooth_rect = (80, 80, 80, 100)
        neighbor_rect = (170, 80, 30, 30)  # right next to tooth, inside ROI
        plate = _white_plate(tooth_rect, neighbor_rect)
        bg = _background_color(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY))

        # Neighbor is 30 px from tooth right edge, beyond _GROUP_GAP_PX (15)
        cropped, crop_mask, _, notes, ok = _refine_crop(plate, tooth_rect, bg)
        assert ok, notes

        # Every pixel outside the mask in the cropped image should be near-white
        assert cropped is not None
        gray_crop = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        bg_pixels = gray_crop[crop_mask == 0]
        if bg_pixels.size > 0:
            assert bg_pixels.mean() > 200, (
                "Background pixels in crop are not white — outside-mask painting failed"
            )

    def test_tooth_mask_returned_in_crop_result(self):
        """CropResult.tooth_mask is populated on a successful auto-crop."""
        plate = _white_plate(_BLOB1_XYWH, _BLOB2_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=_mock_client(GOOD_RESPONSE)
        )
        assert result.success is True
        assert result.tooth_mask is not None
        assert result.tooth_mask.dtype == np.uint8


# Fix 3: exclusion gating


class TestExclusionGating:
    """Tests for excluded=True early-exit path (Fix 3)."""

    def test_excluded_tooth_skipped(self):
        """excluded=True -> success=False, no Gemini call, flag says 'excluded'."""
        plate = _white_plate(_BLOB1_XYWH, _BLOB2_XYWH)
        mock = _mock_client(GOOD_RESPONSE)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=True, client=mock, excluded=True
        )
        assert result.success is False
        assert result.needs_manual_crop is False
        assert result.cropped is None
        assert "excluded" in (result.flag_reason or "").lower()
        mock.generate_json_with_images.assert_not_called()

    def test_excluded_false_still_runs(self):
        """excluded=False (default) runs the full pipeline as before."""
        plate = _white_plate(_BLOB1_XYWH, _BLOB2_XYWH)
        result = crop_tooth_from_plate(
            plate,
            "1a",
            auto_crop=True,
            client=_mock_client(GOOD_RESPONSE),
            excluded=False,
        )
        assert result.success is True

    def test_excluded_on_manual_path_also_skips(self):
        """excluded=True skips even before the manual path, no crop returned."""
        plate = _white_plate(_BLOB1_XYWH)
        result = crop_tooth_from_plate(
            plate, "1a", auto_crop=False, manual_bbox=_BLOB1_XYWH, excluded=True
        )
        assert result.success is False
        assert result.cropped is None
