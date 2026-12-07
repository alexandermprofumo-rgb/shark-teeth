"""Tests OccurrenceMatcher against an in-memory occurrences table."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path


from shark_teeth.occurrence_matcher import (
    OccurrenceMatcher,
    _parse_reference,
    _normalise,
)


# _parse_reference


class TestParseReference:
    def test_standard_format(self):
        assert _parse_reference("Becker et al. 2004") == ("Becker et al.", "2004")

    def test_no_year(self):
        author, year = _parse_reference("Becker et al.")
        assert author == "Becker et al."
        assert year == ""

    def test_blank(self):
        assert _parse_reference("") == ("", "")

    def test_trailing_space(self):
        _, year = _parse_reference("Smith and Jones 1998  ")
        assert year == "1998"

    def test_single_author(self):
        assert _parse_reference("Adnet 2006") == ("Adnet", "2006")


# _normalise


class TestNormalise:
    def test_strips_accents(self):
        assert _normalise("Ávila") == "avila"
        assert _normalise("Åsi") == "asi"

    def test_lowercases(self):
        assert _normalise("Becker Et Al") == "becker et al"

    def test_empty(self):
        assert _normalise("") == ""

    def test_mojibake_tolerant(self):
        # Garbled encoding still produces something to match against
        result = _normalise("Ã\x81vila")
        assert isinstance(result, str)
        assert len(result) > 0


# OccurrenceMatcher

FAKE_CSV_ROWS = [
    {
        "occurrence_no": "1001",
        "identified_name": "Squatina hassei",
        "ref_author": "Becker et al.",
        "ref_pubyr": "2004",
        "bo": "Full citation text",
        "collection_name": "Fairpoint Member, Meade County, South Dakota",
        "reid_no": "NA",
        "flags": "NA",
    },
    {
        "occurrence_no": "1002",
        "identified_name": "Odontaspis aculeatus",
        "ref_author": "Becker et al.",
        "ref_pubyr": "2004",
        "bo": "Full citation text",
        "collection_name": "Fairpoint Member, South Dakota",
        "reid_no": "NA",
        "flags": "NA",
    },
    {
        "occurrence_no": "2001",
        "identified_name": "Squatina hassei",
        "ref_author": "Smith and Jones",
        "ref_pubyr": "1999",
        "bo": "Other citation",
        "collection_name": "Some other locality",
        "reid_no": "NA",
        "flags": "NA",
    },
    {
        "occurrence_no": "3001",
        "identified_name": "Carcharodon carcharias",
        "ref_author": "White et al.",
        "ref_pubyr": "2010",
        "bo": "Another citation",
        "collection_name": "Pacific Ocean",
        "reid_no": "NA",
        "flags": "NA",
    },
]


def _make_matcher(rows: list[dict] = FAKE_CSV_ROWS) -> OccurrenceMatcher:
    """Create an OccurrenceMatcher backed by an in-memory CSV written to a temp file."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        path = Path(f.name)
    matcher = OccurrenceMatcher(path)
    path.unlink(missing_ok=True)
    return matcher


class TestRankCandidates:
    def test_returns_list(self):
        m = _make_matcher()
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei")
        assert isinstance(results, list)

    def test_best_match_is_first(self):
        m = _make_matcher()
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei")
        assert results[0]["occurrence_no"] == "1001"

    def test_year_filter_eliminates_wrong_year(self):
        m = _make_matcher()
        # There are two Squatina hassei entries: 2004 and 1999
        # Asking for 2004 should NOT return the 1999 entry
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei")
        occ_nos = [r["occurrence_no"] for r in results]
        assert "2001" not in occ_nos  # Smith & Jones 1999

    def test_year_filter_only_right_paper(self):
        m = _make_matcher()
        results = m.rank_candidates("Smith and Jones 1999", "Squatina hassei")
        assert results[0]["occurrence_no"] == "2001"

    def test_top_n_respected(self):
        m = _make_matcher()
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei", top_n=1)
        assert len(results) <= 1

    def test_match_score_present_and_bounded(self):
        m = _make_matcher()
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei")
        for r in results:
            assert "match_score" in r
            assert 0.0 <= r["match_score"] <= 1.0

    def test_scores_sorted_descending(self):
        m = _make_matcher()
        results = m.rank_candidates("Becker et al. 2004", "Squatina hassei")
        scores = [r["match_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_min_score_filters_low_matches(self):
        m = _make_matcher()
        # Asking for something completely unrelated should return nothing at high threshold
        results = m.rank_candidates(
            "Unknown author 1800", "Completely fictional species", min_score=0.80
        )
        assert results == []

    def test_locality_boosts_correct_candidate(self):
        m = _make_matcher()
        # Both Becker 2004 entries should be candidates; locality should push 1001 to top
        results = m.rank_candidates(
            "Becker et al. 2004",
            "Squatina hassei",
            locality="Meade County South Dakota",
        )
        assert results[0]["occurrence_no"] == "1001"

    def test_accented_author_matches(self):
        accented_rows = [
            {
                "occurrence_no": "9001",
                "identified_name": "Carcharias acutissima",
                "ref_author": "Ávila et al.",
                "ref_pubyr": "2012",
                "bo": "",
                "collection_name": "Azores",
                "reid_no": "NA",
                "flags": "NA",
            }
        ]
        m = _make_matcher(accented_rows)
        # Query without accent should still match
        results = m.rank_candidates("Avila et al. 2012", "Carcharias acutissima")
        assert len(results) > 0
        assert results[0]["occurrence_no"] == "9001"

    def test_no_year_still_returns_candidates(self):
        m = _make_matcher()
        # Reference without year should skip year filter and rely on fuzzy scores
        results = m.rank_candidates("Becker et al.", "Squatina hassei")
        assert len(results) > 0

    def test_empty_reference_and_species(self):
        m = _make_matcher()
        results = m.rank_candidates("", "")
        # Should not crash; may return results or empty depending on threshold
        assert isinstance(results, list)
