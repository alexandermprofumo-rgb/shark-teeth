"""Runs the EFD and NEF tests on a synthetic tooth outline, standing in for the tests
that need the lab's files.

Stand-ins for the tests that need the lab's sample BMPs and SHAPE files
(requires_lab_data in test_efd.py and test_nef_io.py), so the pipeline is still
exercised end to end when that data is absent.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from shark_teeth.efd import image_to_efd, process_bmp_to_nef
from shark_teeth.nef_io import parse_nef, write_nef

# A crown with two lateral cusplets on a wider root, in a 400 x 400 frame.
_TOOTH = np.array(
    [
        (200, 40),
        (230, 200),
        (262, 182),
        (270, 230),
        (330, 260),
        (340, 320),
        (60, 320),
        (70, 260),
        (130, 230),
        (138, 182),
        (170, 200),
    ],
    dtype=np.int32,
)


def _tooth_image(dark_on_light: bool = True) -> np.ndarray:
    bg, fg = (255, 0) if dark_on_light else (0, 255)
    img = np.full((400, 400), bg, np.uint8)
    cv2.fillPoly(img, [_TOOTH], fg)
    return img


@pytest.mark.parametrize("dark_on_light", [True, False])
def test_image_to_efd_on_synthetic_tooth(dark_on_light):
    res = image_to_efd(_tooth_image(dark_on_light), n_harmonics=20, sample_name="7_1")
    assert res["success"]
    assert not res["needs_manual"]
    assert res["sample"].name == "7_1"
    assert res["sample"].coefficients.shape == (20, 4)
    cx, cy = res["area_centroid"]
    assert 60 < cx < 340 and 40 < cy < 320


def test_polarity_does_not_change_the_shape():
    a = image_to_efd(_tooth_image(True))["sample"].coefficients
    b = image_to_efd(_tooth_image(False))["sample"].coefficients
    assert np.allclose(a, b, atol=1e-6)


def test_nef_from_synthetic_teeth_round_trips(tmp_path):
    paths = []
    for i, scale in enumerate((1.0, 0.8), start=1):
        img = _tooth_image()
        if scale != 1.0:
            img = cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
            )
        p = tmp_path / f"{i}.bmp"
        cv2.imwrite(str(p), img)
        paths.append(p)
    out = tmp_path / "teeth.nef"
    results = process_bmp_to_nef(
        paths, out, n_harmonics=20, sample_names=["1_1", "2_1"]
    )
    assert all(r["success"] for r in results)

    nef = parse_nef(out)
    assert nef.n_harmonics == 20
    assert [s.name for s in nef.samples] == ["1_1", "2_1"]
    # Longest-radius normalization makes the outline scale-invariant.
    assert np.allclose(
        nef.samples[0].coefficients, nef.samples[1].coefficients, atol=0.02
    )

    rewritten = tmp_path / "teeth2.nef"
    write_nef(nef, rewritten)
    assert out.read_bytes() == rewritten.read_bytes()
