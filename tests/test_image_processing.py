"""Tests outline extraction and orientation on synthetic images, with no tooth images or
API calls.
"""

from __future__ import annotations


import cv2
import numpy as np
import pytest

from shark_teeth.image_processing import (
    ProcessingResult,
    apply_transform,
    check_connectivity,
    find_tooth_contour,
    load_image,
    process_image,
    save_bmp,
    _principal_axis_angle,
    _crown_is_at_top,
    _threshold,
)


# Synthetic image helpers


def _white_canvas(h: int = 300, w: int = 200) -> np.ndarray:
    """White BGR canvas."""
    return np.ones((h, w, 3), dtype=np.uint8) * 255


def _draw_vertical_ellipse(
    canvas: np.ndarray,
    cy: int | None = None,
    cx: int | None = None,
    axes: tuple[int, int] = (30, 80),
    color: int = 0,
) -> np.ndarray:
    """Draw a dark vertical ellipse (simulates a tooth oriented crown-up)."""
    h, w = canvas.shape[:2]
    cy = cy or h // 2
    cx = cx or w // 2
    cv2.ellipse(canvas, (cx, cy), axes, 0, 0, 360, (color, color, color), -1)
    return canvas


def _draw_triangle_crown(
    canvas: np.ndarray,
    tip_y: int = 50,
    cx: int = 100,
    base_y: int = 220,
    half_base: int = 30,
) -> np.ndarray:
    """Draw a triangle simulating a tooth with a pointed crown at top."""
    pts = np.array(
        [[cx, tip_y], [cx - half_base, base_y], [cx + half_base, base_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], (0, 0, 0))
    return canvas


def _synthetic_tooth_bgr(h=300, w=200, rotation_deg=0.0) -> np.ndarray:
    """
    Create a white canvas with a dark triangle crown-at-top.
    Optionally pre-rotated by rotation_deg degrees.
    """
    canvas = _white_canvas(h, w)
    _draw_triangle_crown(canvas, tip_y=40, cx=w // 2, base_y=h - 40, half_base=40)
    if rotation_deg != 0.0:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -rotation_deg, 1.0)
        canvas = cv2.warpAffine(canvas, M, (w, h), borderValue=255)
    return canvas


def _to_bytes(img: np.ndarray, ext: str = ".jpg") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


# load_image


class TestLoadImage:
    def test_load_from_ndarray(self):
        arr = _synthetic_tooth_bgr()
        result = load_image(arr)
        assert result.shape == arr.shape

    def test_load_from_bytes(self):
        arr = _synthetic_tooth_bgr()
        raw = _to_bytes(arr)
        loaded = load_image(raw)
        assert loaded.shape == arr.shape

    def test_load_from_path(self, tmp_path):
        arr = _synthetic_tooth_bgr()
        p = tmp_path / "tooth.jpg"
        cv2.imwrite(str(p), arr)
        loaded = load_image(p)
        assert loaded.shape == arr.shape

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/tooth.jpg")

    def test_bad_bytes_raises(self):
        with pytest.raises(ValueError):
            load_image(b"not an image at all!!!")


# _threshold


class TestThreshold:
    def test_returns_binary_mask(self):
        img = _synthetic_tooth_bgr()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask, method = _threshold(gray)
        unique = set(np.unique(mask))
        assert unique <= {0, 255}

    def test_tooth_pixels_are_foreground(self):
        img = _synthetic_tooth_bgr()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        # The centre of the triangle should be foreground (255)
        h, w = mask.shape
        assert mask[h // 2, w // 2] == 255

    def test_returns_method_string(self):
        img = _synthetic_tooth_bgr()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, method = _threshold(gray)
        assert method in ("otsu", "adaptive")


# check_connectivity


class TestCheckConnectivity:
    def test_solid_ellipse_is_connected(self):
        canvas = _white_canvas(300, 200)
        _draw_vertical_ellipse(canvas)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        needs_tuning, note = check_connectivity(mask)
        assert needs_tuning is False
        assert "single" in note.lower() or "component" in note.lower()

    def test_two_blobs_flag_tuning(self):
        canvas = _white_canvas(300, 200)
        # Draw two separate ellipses
        cv2.ellipse(canvas, (60, 100), (20, 50), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(canvas, (140, 100), (20, 50), 0, 0, 360, (0, 0, 0), -1)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        needs_tuning, _ = check_connectivity(mask)
        assert needs_tuning is True

    def test_empty_mask_flags_tuning(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        needs_tuning, _ = check_connectivity(mask)
        assert needs_tuning is True


# find_tooth_contour


class TestFindToothContour:
    def test_returns_ndarray(self):
        canvas = _white_canvas()
        _draw_vertical_ellipse(canvas)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        assert isinstance(contour, np.ndarray)
        assert contour.ndim == 3

    def test_largest_contour_selected(self):
        canvas = _white_canvas(300, 200)
        # Small blob and large blob
        cv2.ellipse(canvas, (50, 80), (10, 10), 0, 0, 360, (0, 0, 0), -1)  # small
        cv2.ellipse(canvas, (130, 150), (40, 80), 0, 0, 360, (0, 0, 0), -1)  # large
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        x, y, w, h = cv2.boundingRect(contour)
        # Large ellipse is centred around x=130, so bounding box should include it
        assert x > 80

    def test_no_foreground_raises(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        with pytest.raises(ValueError):
            find_tooth_contour(mask)


# _principal_axis_angle


class TestPrincipalAxisAngle:
    def test_vertical_ellipse_near_90_degrees(self):
        canvas = _white_canvas(300, 200)
        _draw_vertical_ellipse(canvas, axes=(30, 90))
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        angle = _principal_axis_angle(contour)
        # Principal axis should be near vertical (±90°)
        assert abs(abs(angle) - 90) < 25, f"Expected ~90°, got {angle:.1f}°"

    def test_horizontal_ellipse_near_0_degrees(self):
        canvas = _white_canvas(200, 300)
        _draw_vertical_ellipse(canvas, axes=(90, 30))  # wide ellipse
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        angle = _principal_axis_angle(contour)
        assert abs(angle) < 25 or abs(abs(angle) - 180) < 25, (
            f"Expected ~0° or ~180°, got {angle:.1f}°"
        )


# _crown_is_at_top


class TestCrownIsAtTop:
    def test_triangle_crown_at_top(self):
        canvas = _white_canvas()
        _draw_triangle_crown(canvas, tip_y=40, cx=100, base_y=260, half_base=50)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        is_up, conf = _crown_is_at_top(mask, contour)
        assert is_up is True

    def test_triangle_crown_at_bottom_detected(self):
        canvas = _white_canvas()
        # Flip: wide base at top, tip at bottom
        pts = np.array([[100, 260], [50, 40], [150, 40]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], (0, 0, 0))
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        mask, _ = _threshold(gray)
        contour = find_tooth_contour(mask)
        is_up, conf = _crown_is_at_top(mask, contour)
        assert is_up is False


# process_image (integration)


class TestProcessImage:
    def test_returns_processing_result(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        assert isinstance(result, ProcessingResult)

    def test_rotation_is_float(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        assert isinstance(result.proposed_rotation_deg, float)

    def test_mirror_is_bool(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        assert isinstance(result.proposed_mirror, bool)

    def test_contour_is_ndarray(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        assert isinstance(result.contour, np.ndarray)

    def test_solid_tooth_not_flagged_for_tuning(self):
        # A clean single-blob tooth should not need manual tuning
        canvas = _white_canvas()
        _draw_vertical_ellipse(canvas, axes=(30, 80))
        result = process_image(canvas)
        assert result.needs_manual_tuning is False

    def test_accepts_bytes_input(self):
        img = _synthetic_tooth_bgr()
        raw = _to_bytes(img)
        result = process_image(raw)
        assert isinstance(result, ProcessingResult)

    def test_upright_triangle_needs_minimal_rotation(self):
        # Crown-up triangle: principal axis ≈ vertical, so rotation should be small
        img = _synthetic_tooth_bgr(rotation_deg=0.0)
        result = process_image(img)
        # After processing, effective rotation should be small (crown already up)
        # The proposed rotation brings it to vertical, for an already-vertical tooth
        # it should be near 0 or 180 (both orientations are "vertical")
        rot = result.proposed_rotation_deg % 180
        assert rot < 45 or rot > 135, (
            f"Expected near-vertical, got {result.proposed_rotation_deg:.1f}°"
        )


# apply_transform & save_bmp


class TestTransformAndSave:
    def test_apply_transform_returns_ndarray(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        out = apply_transform(img, result)
        assert isinstance(out, np.ndarray)
        assert out.shape == img.shape

    def test_mirror_flips_horizontally(self):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        result.proposed_mirror = True
        result.proposed_rotation_deg = 0.0
        out = apply_transform(img, result)
        # Flipped image should differ from original
        assert not np.array_equal(out, img)

    def test_save_bmp_writes_file(self, tmp_path):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        out_path = tmp_path / "tooth.bmp"
        returned = save_bmp(img, result, out_path)
        assert returned == out_path
        assert out_path.exists()
        assert out_path.stat().st_size > 0

    def test_save_bmp_readable_by_opencv(self, tmp_path):
        img = _synthetic_tooth_bgr()
        result = process_image(img)
        out_path = tmp_path / "tooth.bmp"
        save_bmp(img, result, out_path)
        loaded = cv2.imread(str(out_path))
        assert loaded is not None
        assert loaded.shape == img.shape
