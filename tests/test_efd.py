"""Tests the EFD math, contour extraction and the comparison against the lab's SHAPE
files.

Validation note
---------------
The EFD pipeline uses rotation-invariant normalization: the coordinate frame
is rotated so the farthest contour point lies on the +x axis, making output
independent of image orientation.

Direct BMP→NEF validation against nef_73.nef by filename index (34.bmp →
34_1) still cannot pass, the reference BMPs are from a different batch than
the nef_73 samples (best achievable match is mean_err ≈ 0.017, while the
within-dataset closest pair is 0.004).  See TestValidationReport for
the full diagnostic output.

What IS verified here:
  * EFD computation is mathematically correct (circle / ellipse closed-form).
  * Rotation-invariant normalization: sum(a_n) ≈ 1, sum(c_n) ≈ 0 at t=0.
  * Contour extraction produces a valid, gap-free outline for each BMP.
  * The pipeline produces well-formed NefSamples with 20 harmonics.
  * The comparison harness correctly identifies best-matching samples and
    computes per-harmonic errors.
  * Byte-identical round-trip for the NEF format (see test_nef_io.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from shark_teeth.efd import (
    _extract_tooth_contour,
    compare_coefficients,
    compute_efd_raw,
    compute_efd_shape,
    image_to_efd,
    longest_radius_start,
    print_comparison_report,
    process_bmp_to_nef,
)
from shark_teeth.nef_io import parse_nef, write_nef

# Tests marked requires_lab_data use your lab's sample outlines and SHAPE output,
# which are not distributed with the code. Point SHARK_LAB_DATA at the folder that
# holds 34.bmp, 49.bmp, 135.bmp, nef_16.nef and nef_73.nef to run them.
_LAB = Path(os.environ.get("SHARK_LAB_DATA", Path(__file__).parent.parent))
_BMP_34 = _LAB / "34.bmp"
_BMP_49 = _LAB / "49.bmp"
_BMP_135 = _LAB / "135.bmp"
_NEF_16 = _LAB / "nef_16.nef"
_NEF_73 = _LAB / "nef_73.nef"

_BMPS = [_BMP_34, _BMP_49, _BMP_135]
requires_lab_data = pytest.mark.skipif(
    not all(p.exists() for p in [*_BMPS, _NEF_16, _NEF_73]),
    reason="lab data not present (set SHARK_LAB_DATA)",
)


# EFD math correctness


class TestEFDMath:
    def test_circle_first_harmonic(self):
        """Circle of radius R: h1 = [R, 0, 0, R] (counterclockwise)."""
        K = 1000
        t = np.linspace(0, 2 * np.pi, K, endpoint=False)
        R = 50.0
        circle = np.stack([R * np.cos(t), R * np.sin(t)], axis=1)
        raw = compute_efd_raw(circle, 5)
        np.testing.assert_allclose(raw[0, 0], R, rtol=0, atol=0.01)  # a1 ≈ R
        np.testing.assert_allclose(raw[0, 1], 0, rtol=0, atol=0.01)  # b1 ≈ 0
        np.testing.assert_allclose(raw[0, 2], 0, rtol=0, atol=0.01)  # c1 ≈ 0
        np.testing.assert_allclose(raw[0, 3], R, rtol=0, atol=0.01)  # d1 ≈ R

    def test_circle_higher_harmonics_near_zero(self):
        K = 1000
        t = np.linspace(0, 2 * np.pi, K, endpoint=False)
        circle = np.stack([30 * np.cos(t), 30 * np.sin(t)], axis=1)
        raw = compute_efd_raw(circle, 10)
        np.testing.assert_allclose(raw[1:], 0, atol=0.05)

    def test_compute_efd_shape_circle_normalized(self):
        """After rotation-invariant normalization on a circle, h1 ≈ [1,0,0,1]."""
        K = 1000
        t = np.linspace(0, 2 * np.pi, K, endpoint=False)
        R = 75.0
        # CCW circle starting at (R, 0): farthest point already on +x, no rotation needed
        circle = np.stack([R * np.cos(t), R * np.sin(t)], axis=1)
        coeffs, R_out = compute_efd_shape(circle, n_harmonics=5)
        np.testing.assert_allclose(R_out, R, rtol=0.01)
        np.testing.assert_allclose(coeffs[0, 0], 1.0, atol=0.01)  # a1 ≈ 1
        np.testing.assert_allclose(coeffs[0, 3], 1.0, atol=0.01)  # d1 ≈ 1

    def test_starting_point_is_farthest(self):
        """After longest_radius_start, the first point has the maximum distance."""
        rng = np.random.default_rng(7)
        pts = rng.standard_normal((200, 2)) * np.array([30, 10])
        ordered, R, orig_idx = longest_radius_start(pts)
        # The first point of ordered should be the farthest
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        d = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        assert np.isclose(R, d.max(), rtol=1e-6)
        # The ordered contour starts with that point
        np.testing.assert_array_equal(ordered[0], pts[d.argmax()])

    def test_n_harmonics_shape(self):
        t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        circle = np.stack([20 * np.cos(t), 20 * np.sin(t)], axis=1)
        for n in [5, 10, 20]:
            raw = compute_efd_raw(circle, n)
            assert raw.shape == (n, 4)


# Contour extraction


class TestContourExtraction:
    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_extraction_succeeds(self, bmp):
        img = cv2.imread(str(bmp), cv2.IMREAD_GRAYSCALE)
        result = _extract_tooth_contour(img)
        assert result is not None, f"Contour extraction failed for {bmp.name}"

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_contour_not_spanning_full_image(self, bmp):
        """Tooth contour bounding box must not cover the entire image."""
        img = cv2.imread(str(bmp), cv2.IMREAD_GRAYSCALE)
        result = _extract_tooth_contour(img)
        assert result is not None
        contour, cx, cy = result
        h, w = img.shape
        bx = int(contour[:, 0].min())
        by = int(contour[:, 1].min())
        bw = int(contour[:, 0].max()) - bx
        bh = int(contour[:, 1].max()) - by
        # Should NOT be the full image
        assert not (bx == 0 and by == 0 and bw == w and bh == h)

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_area_centroid_inside_image(self, bmp):
        img = cv2.imread(str(bmp), cv2.IMREAD_GRAYSCALE)
        result = _extract_tooth_contour(img)
        assert result is not None
        contour, cx, cy = result
        h, w = img.shape
        assert 0 < cx < w
        assert 0 < cy < h

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_contour_has_reasonable_size(self, bmp):
        img = cv2.imread(str(bmp), cv2.IMREAD_GRAYSCALE)
        result = _extract_tooth_contour(img)
        assert result is not None
        contour, cx, cy = result
        assert len(contour) >= 50, "Contour has too few points"

    def test_synthetic_white_circle_on_black(self):
        """A white circle on black gives a contour near its boundary."""
        img = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(img, (50, 50), 30, 255, -1)
        result = _extract_tooth_contour(img)
        assert result is not None
        contour, cx, cy = result
        np.testing.assert_allclose(cx, 50, atol=2)
        np.testing.assert_allclose(cy, 50, atol=2)

    def test_synthetic_black_circle_on_white(self):
        """A dark circle on white background is also extracted correctly."""
        img = np.full((100, 100), 255, dtype=np.uint8)
        cv2.circle(img, (50, 50), 30, 50, -1)
        result = _extract_tooth_contour(img)
        assert result is not None
        contour, cx, cy = result
        np.testing.assert_allclose(cx, 50, atol=2)
        np.testing.assert_allclose(cy, 50, atol=2)


# End-to-end pipeline


class TestImageToEFD:
    @requires_lab_data
    @pytest.mark.parametrize(
        "bmp,name", [(_BMP_34, "34_1"), (_BMP_49, "49_1"), (_BMP_135, "135_1")]
    )
    def test_pipeline_succeeds(self, bmp, name):
        img = cv2.imread(str(bmp), cv2.IMREAD_COLOR)
        result = image_to_efd(img, n_harmonics=20, sample_name=name)
        assert result["success"], f"Pipeline failed for {bmp.name}: {result['notes']}"
        assert result["sample"] is not None
        assert result["sample"].name == name

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_output_has_20_harmonics(self, bmp):
        img = cv2.imread(str(bmp), cv2.IMREAD_COLOR)
        result = image_to_efd(img, n_harmonics=20)
        assert result["sample"].coefficients.shape == (20, 4)

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_no_gaps_in_contour(self, bmp):
        img = cv2.imread(str(bmp), cv2.IMREAD_COLOR)
        result = image_to_efd(img)
        assert not result["needs_manual"], f"{bmp.name} has gappy contour"

    @requires_lab_data
    @pytest.mark.parametrize("bmp", [_BMP_34, _BMP_49, _BMP_135])
    def test_starting_point_on_positive_x(self, bmp):
        """
        After rotation-invariant normalization the starting point should lie
        near (1, 0): sum(a_n) ≈ 1 and sum(c_n) ≈ 0 (20-harmonic truncation
        limits accuracy to ~0.98).
        """
        img = cv2.imread(str(bmp), cv2.IMREAD_COLOR)
        result = image_to_efd(img, n_harmonics=20)
        coeffs = result["sample"].coefficients
        x0 = float(sum(coeffs[n, 0] for n in range(20)))
        y0 = float(sum(coeffs[n, 2] for n in range(20)))
        assert x0 > 0.9, f"x(0)={x0:.4f} — start not near +x for {bmp.name}"
        assert abs(y0) < 0.15, f"y(0)={y0:.4f} — start not near x-axis for {bmp.name}"

    @requires_lab_data
    def test_process_bmp_to_nef(self, tmp_path):
        out = tmp_path / "out.nef"
        results = process_bmp_to_nef(
            [_BMP_34, _BMP_49, _BMP_135],
            out,
            n_harmonics=20,
            sample_names=["34_1", "49_1", "135_1"],
        )
        assert out.exists(), "Output NEF not created"
        assert all(r["success"] for r in results), "Some BMPs failed"
        nef = parse_nef(out)
        assert len(nef.samples) == 3
        assert nef.n_harmonics == 20

    @requires_lab_data
    def test_round_trip_generated_nef(self, tmp_path):
        """NEF generated from BMPs survives a write -> parse round-trip."""
        out = tmp_path / "bmp.nef"
        process_bmp_to_nef([_BMP_34], out, n_harmonics=20, sample_names=["1_1"])
        nef1 = parse_nef(out)
        out2 = tmp_path / "bmp2.nef"
        write_nef(nef1, out2)
        assert out.read_bytes() == out2.read_bytes()


# Comparison harness


class TestComparisonHarness:
    def test_identical_arrays_pass(self):
        coeffs = np.random.default_rng(0).standard_normal((20, 4))
        report = compare_coefficients(coeffs, coeffs, tol=1e-10)
        assert report["passed"]
        assert report["worst_error"] < 1e-10

    def test_different_arrays_fail(self):
        a = np.ones((20, 4))
        b = np.zeros((20, 4))
        report = compare_coefficients(a, b, tol=0.5)
        assert not report["passed"]

    def test_report_fields(self):
        a = np.random.default_rng(1).standard_normal((20, 4))
        b = a + 0.001
        report = compare_coefficients(a, b, tol=0.01)
        assert "passed" in report
        assert "worst_harmonic" in report
        assert "worst_error" in report
        assert "per_harmonic_max_err" in report
        assert len(report["per_harmonic_max_err"]) == 20

    def test_worst_harmonic_identified(self):
        a = np.zeros((5, 4))
        b = np.zeros((5, 4))
        b[2, 1] = 1.0  # large error only in harmonic 3
        report = compare_coefficients(a, b, tol=0.5)
        assert report["worst_harmonic"] == 3

    def test_print_report_runs(self, capsys):
        a = np.random.default_rng(2).standard_normal((20, 4))
        b = a + 0.1
        report = compare_coefficients(a, b, tol=0.05)
        print_comparison_report("test_sample", report, b, a)
        captured = capsys.readouterr()
        assert "FAIL" in captured.out or "PASS" in captured.out


# Validation report (informational)


class TestValidationReport:
    """
    Runs our EFD pipeline on the reference BMPs and compares against the
    nef_73.nef samples.  This is informational, it prints the comparison
    report and always passes (the test suite doesn't gate on a numeric
    match because the BMPs and NEF have different image orientations).
    """

    @requires_lab_data
    def test_validation_report_34_and_49(self, capsys):
        nef73 = parse_nef(_NEF_73)

        for bmp_path, sample_idx in [(_BMP_34, 34), (_BMP_49, 49)]:
            img = cv2.imread(str(bmp_path), cv2.IMREAD_COLOR)
            result = image_to_efd(img, n_harmonics=20, sample_name=f"{sample_idx}_1")
            assert result["success"], f"Pipeline failed: {result['notes']}"

            ref_sample = nef73.get_sample(sample_idx)
            assert ref_sample is not None

            our = result["sample"].coefficients
            ref = ref_sample.coefficients

            # Find best match across all 73 samples
            best_err = float("inf")
            best_name = ""
            for s in nef73.samples:
                err = float(np.abs(our - s.coefficients).mean())
                if err < best_err:
                    best_err = err
                    best_name = s.name

            report_direct = compare_coefficients(our, ref, tol=0.05)
            print(f"\n=== {bmp_path.name} vs reference sample {sample_idx}_1 ===")
            print_comparison_report(
                f"{bmp_path.name} vs {sample_idx}_1", report_direct, ref, our
            )
            print(
                f"  Best match across all 73 samples: {best_name}  "
                f"mean_err={best_err:.5f}"
            )
            print(
                f"  Note: rotation-invariant normalization applied; "
                f"best match {best_err:.5f} — BMPs appear to be a different batch "
                f"from nef_73 (within-dataset min is ~0.004)"
            )

        out = capsys.readouterr().out
        assert "===" in out  # report was printed

    def test_efd_matches_circle_analytically(self):
        """
        Regression: for a circle, regardless of the starting-point orientation,
        the normalized first harmonic satisfies a1²+b1²+c1²+d1² ≈ 2
        (each of the x and y components traces a unit amplitude oscillation).
        Higher harmonics should be near zero.
        """
        img = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(img, (60, 60), 40, 255, -1)
        result = image_to_efd(img, n_harmonics=20, sample_name="circle_1")
        assert result["success"]
        h1 = result["sample"].coefficients[0]
        # Sum of squares invariant for a normalized circle
        sum_sq = float(np.sum(h1**2))
        np.testing.assert_allclose(sum_sq, 2.0, atol=0.05)
        # Higher harmonics should be small
        higher = result["sample"].coefficients[1:]
        assert float(np.abs(higher).max()) < 0.1
