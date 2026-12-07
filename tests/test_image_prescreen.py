"""Tests figure extraction on a real PDF and figure ranking with a mocked Gemini client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import cv2
import pytest

from shark_teeth.gemini_client import GeminiClient
from shark_teeth.image_prescreen import (
    FigureImage,
    PrescreenResult,
    _composite_score,
    extract_figures,
    rank_figures,
)

PDF_PATH = Path("Becker et al., 2004.pdf")


# _composite_score


class TestCompositeScore:
    def test_perfect_labial_scores_highest(self):
        item = {
            "completeness": "high",
            "contrast": "high",
            "view": "labial",
            "suitable": True,
        }
        assert _composite_score(item) == pytest.approx(1.0, abs=0.01)

    def test_low_quality_scores_low(self):
        item = {
            "completeness": "low",
            "contrast": "low",
            "view": "unclear",
            "suitable": False,
        }
        assert _composite_score(item) < 0.20

    def test_lingual_scores_below_labial(self):
        labial = {
            "completeness": "high",
            "contrast": "high",
            "view": "labial",
            "suitable": True,
        }
        lingual = {
            "completeness": "high",
            "contrast": "high",
            "view": "lingual",
            "suitable": True,
        }
        assert _composite_score(labial) > _composite_score(lingual)

    def test_unknown_view_handled_gracefully(self):
        item = {
            "completeness": "medium",
            "contrast": "medium",
            "view": "UNKNOWN_VIEW",
            "suitable": False,
        }
        score = _composite_score(item)
        assert 0.0 <= score <= 1.0


# extract_figures


@pytest.mark.skipif(not PDF_PATH.exists(), reason="Becker 2004 PDF not present")
class TestExtractFigures:
    def test_returns_list_of_figure_images(self):
        figs = extract_figures(PDF_PATH)
        assert isinstance(figs, list)
        assert all(isinstance(f, FigureImage) for f in figs)

    def test_skips_fullpage_scans(self):
        figs = extract_figures(PDF_PATH)
        for f in figs:
            assert f.width * f.height < 4_000_000, (
                f"Full-page scan not filtered: {f.width}x{f.height}"
            )

    def test_extracts_at_least_one_figure(self):
        figs = extract_figures(PDF_PATH)
        assert len(figs) >= 1

    def test_image_bytes_non_empty(self):
        figs = extract_figures(PDF_PATH)
        for f in figs:
            assert len(f.image_bytes) > 0

    def test_mime_type_valid(self):
        figs = extract_figures(PDF_PATH)
        for f in figs:
            assert f.mime_type in ("image/jpeg", "image/png")

    def test_page_filter(self):
        all_figs = extract_figures(PDF_PATH)
        page5_figs = extract_figures(PDF_PATH, pages=[5])
        assert len(page5_figs) <= len(all_figs)
        for f in page5_figs:
            assert f.page == 5


# rank_figures (mocked Gemini)


def _make_figure(width=500, height=700, page=5) -> FigureImage:
    """Synthetic FigureImage with minimal JPEG bytes."""
    canvas = np.ones((height, width, 3), dtype=np.uint8) * 200
    ok, buf = cv2.imencode(".jpg", canvas)
    return FigureImage(
        xref=1,
        image_bytes=buf.tobytes(),
        mime_type="image/jpeg",
        page=page,
        width=width,
        height=height,
    )


def _mock_client(response) -> GeminiClient:
    client = MagicMock(spec=GeminiClient)
    client.generate_json_with_images.return_value = response
    return client


GOOD_VISION_RESPONSE = [
    {
        "image_index": 1,
        "completeness": "high",
        "contrast": "high",
        "view": "labial",
        "suitable": True,
        "notes": "Clean labial view, root and crown both visible.",
    },
    {
        "image_index": 2,
        "completeness": "medium",
        "contrast": "low",
        "view": "lingual",
        "suitable": False,
        "notes": "Poor contrast, root partially obscured.",
    },
]


class TestRankFigures:
    def test_returns_list_of_prescreen_results(self):
        figs = [_make_figure(), _make_figure(page=6)]
        results = rank_figures(
            figs, "Squatina hassei", _mock_client(GOOD_VISION_RESPONSE)
        )
        assert isinstance(results, list)
        assert all(isinstance(r, PrescreenResult) for r in results)

    def test_best_result_has_rank_1(self):
        figs = [_make_figure(), _make_figure(page=6)]
        results = rank_figures(
            figs, "Squatina hassei", _mock_client(GOOD_VISION_RESPONSE)
        )
        assert results[0].rank == 1

    def test_labial_outranks_lingual(self):
        figs = [_make_figure(), _make_figure(page=6)]
        results = rank_figures(
            figs, "Squatina hassei", _mock_client(GOOD_VISION_RESPONSE)
        )
        assert results[0].view == "labial"

    def test_scores_sorted_descending(self):
        figs = [_make_figure(), _make_figure(page=6)]
        results = rank_figures(
            figs, "Squatina hassei", _mock_client(GOOD_VISION_RESPONSE)
        )
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_figures_returns_empty(self):
        results = rank_figures([], "Squatina hassei", _mock_client([]))
        assert results == []

    def test_bad_gemini_response_handled(self):
        # Non-list response should not crash
        results = rank_figures(
            [_make_figure()], "Squatina hassei", _mock_client("oops")
        )
        assert isinstance(results, list)

    def test_out_of_range_image_index_skipped(self):
        bad_response = [
            {
                "image_index": 99,
                "completeness": "high",
                "contrast": "high",
                "view": "labial",
                "suitable": True,
                "notes": "",
            }
        ]
        results = rank_figures([_make_figure()], "x", _mock_client(bad_response))
        assert results == []
