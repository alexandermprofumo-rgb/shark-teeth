"""Tests .nef parsing and byte-identical round trips."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from shark_teeth.nef_io import NefFile, NefSample, parse_nef, write_nef

# Tests marked requires_lab_data use your lab's sample outlines and SHAPE output,
# which are not distributed with the code. Point SHARK_LAB_DATA at the folder that
# holds 34.bmp, 49.bmp, 135.bmp, nef_16.nef and nef_73.nef to run them.
_LAB = Path(os.environ.get("SHARK_LAB_DATA", Path(__file__).parent.parent))
_NEF_16 = _LAB / "nef_16.nef"
_NEF_73 = _LAB / "nef_73.nef"
requires_lab_data = pytest.mark.skipif(
    not (_NEF_16.exists() and _NEF_73.exists()),
    reason="lab data not present (set SHARK_LAB_DATA)",
)


@requires_lab_data
class TestParseNef:
    def test_nef16_sample_count(self):
        nef = parse_nef(_NEF_16)
        assert len(nef.samples) == 16

    def test_nef73_sample_count(self):
        nef = parse_nef(_NEF_73)
        assert len(nef.samples) == 73

    def test_harmonic_count(self):
        nef = parse_nef(_NEF_16)
        assert nef.n_harmonics == 20

    def test_coefficient_shape(self):
        nef = parse_nef(_NEF_16)
        for s in nef.samples:
            assert s.coefficients.shape == (20, 4)

    def test_sample_names(self):
        nef = parse_nef(_NEF_16)
        for i, s in enumerate(nef.samples, start=1):
            assert s.name == f"{i}_1"

    def test_first_harmonic_sample1_nef16(self):
        nef = parse_nef(_NEF_16)
        h1 = nef.samples[0].coefficients[0]
        np.testing.assert_allclose(
            h1,
            [1.0310430e00, -1.0143591e-01, -3.4975714e-03, 9.3775218e-01],
            rtol=0,
            atol=1e-7,
        )

    def test_shared_first_sample_between_files(self):
        """Both NEF files describe the same collection; sample 1_1 is identical."""
        nef16 = parse_nef(_NEF_16)
        nef73 = parse_nef(_NEF_73)
        np.testing.assert_array_equal(
            nef16.samples[0].coefficients,
            nef73.samples[0].coefficients,
        )

    def test_get_sample_by_index(self):
        nef = parse_nef(_NEF_73)
        s34 = nef.get_sample(34)
        assert s34 is not None
        assert s34.name == "34_1"

    def test_get_sample_out_of_range(self):
        nef = parse_nef(_NEF_16)
        assert nef.get_sample(17) is None


# Round-trip


class TestRoundTrip:
    def _round_trip(self, src: Path) -> tuple[bytes, bytes]:
        nef = parse_nef(src)
        with tempfile.NamedTemporaryFile(suffix=".nef", delete=False) as f:
            tmp = Path(f.name)
        write_nef(nef, tmp)
        original = src.read_bytes()
        rewritten = tmp.read_bytes()
        tmp.unlink(missing_ok=True)
        return original, rewritten

    @requires_lab_data
    def test_nef16_byte_identical(self):
        original, rewritten = self._round_trip(_NEF_16)
        assert original == rewritten, (
            f"Round-trip mismatch: original={len(original)}B  "
            f"rewritten={len(rewritten)}B"
        )

    @requires_lab_data
    def test_nef73_byte_identical(self):
        original, rewritten = self._round_trip(_NEF_73)
        assert original == rewritten

    def test_write_read_synthetic(self, tmp_path):
        """Write a synthetic NefFile and read it back; coefficients survive."""
        rng = np.random.default_rng(42)
        coeffs = rng.standard_normal((20, 4))
        nef = NefFile(
            n_harmonics=20,
            samples=[NefSample(name="1_1", coefficients=coeffs)],
        )
        p = tmp_path / "test.nef"
        write_nef(nef, p)
        nef2 = parse_nef(p)
        np.testing.assert_allclose(
            nef2.samples[0].coefficients, coeffs, rtol=0, atol=1e-7
        )
