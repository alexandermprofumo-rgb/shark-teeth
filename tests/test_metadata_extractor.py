"""Tests caption detection and metadata extraction without real API calls or PDFs."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from shark_teeth.metadata_extractor import (
    _normalize_species,
    check_exclusion,
    extract_from_caption,
)
from shark_teeth.gemini_client import GeminiClient
from shark_teeth.schema import Confidence, ReviewRow


# Exclusion rules


class TestCheckExclusion:
    @pytest.mark.parametrize(
        "species,expected_reason_fragment",
        [
            ("cf. Carcharodon carcharias", "cf."),
            ("aff. Lamna nasus", "aff."),
            ("ex gr. Isurus hastalis", "ex gr."),
            ("Carcharodon sp.", "sp."),
            ("Selachimorpha indet.", "indet."),
            ("?Otodus obliquus", "?"),
            ("Lamna sensu lato", "sensu"),
            ("Carcharhinidae fam. indet.", "family"),
            (None, "missing"),
            ("", "missing"),
        ],
    )
    def test_excluded_species(self, species, expected_reason_fragment):
        excluded, reason = check_exclusion(species)
        assert excluded is True, f"Expected {species!r} to be excluded"
        assert expected_reason_fragment in reason.lower(), (
            f"Expected '{expected_reason_fragment}' in reason '{reason}'"
        )

    @pytest.mark.parametrize(
        "species",
        [
            "Carcharodon carcharias",
            "Protosqualus glickmani",
            "Isurus hastalis",
            "Lamna nasus",
            "Otodus obliquus",
            "Carcharocles megalodon",
            # Validly-NAMED new species carry a "sp. nov."/"gen. et sp. nov." annotation
            # after a real binomial, they must NOT be excluded as open-nomenclature "sp."
            "Cretalamna sarcoportheta sp. nov.",
            "Cretalamna catoxodon sp. nov.",
            "Cardabiodon ricki gen. et sp. nov.",
        ],
    )
    def test_valid_species_not_excluded(self, species):
        excluded, reason = check_exclusion(species)
        assert excluded is False, (
            f"{species!r} should NOT be excluded (got reason: {reason})"
        )
        assert reason is None


class TestNormalizeSpecies:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Cretalamna sarcoportheta sp. nov.", "Cretalamna sarcoportheta"),
            ("Cretalamna catoxodon sp. n.", "Cretalamna catoxodon"),
            ("Cardabiodon ricki gen. et sp. nov.", "Cardabiodon ricki"),
            ("Hybodus bidentatus comb. nov.", "Hybodus bidentatus"),
            # No annotation -> unchanged
            ("Carcharias taurus", "Carcharias taurus"),
            ("Cretalamna sp.", "Cretalamna sp."),
            (None, None),
        ],
    )
    def test_strips_new_taxon_annotation(self, raw, expected):
        assert _normalize_species(raw) == expected


# extract_from_caption (with mocked Gemini)

FAKE_CAPTION = (
    "Fig. 2A. Labial view of Protosqualus glickmani (Nessov & Golovneva, 1990). "
    "Specimen COLL-VU 1, symphysial tooth, lower jaw, left side. Scale bar 5 mm. "
    "Adnet et al. 2008."
)

FAKE_PAPER_TEXT = (
    "Adnet S, Cappetta H, Elnahas S, Strougo A. 2008. "
    "New Priabonian–Rupelian selachian fauna from Egypt. "
    "Palaeontographica Abt A 285:33–82."
)

FAKE_GEMINI_RESPONSE = {
    "Species": "Protosqualus glickmani",
    "Individual_ID": None,
    "Specimen": "COLL-VU 1",
    "PBDB_occurrence": None,
    "Number": None,
    "Position": "symphysial",
    "Jaw": "lower",
    "Side": "left",
    "Sex": None,
    "Body_length": None,
    "Length_type": None,
    "View": "labial",
    "Mirrored": "No",
    "Reference": "Adnet et al. 2008",
    "Figure": "2A",
    "Notes": None,
    "confidence": {
        "Species": "high",
        "Individual_ID": "medium",
        "Specimen": "high",
        "PBDB_occurrence": "needs_review",
        "Number": "medium",
        "Position": "high",
        "Jaw": "high",
        "Side": "high",
        "Sex": "medium",
        "Body_length": "needs_review",
        "Length_type": "medium",
        "View": "high",
        "Mirrored": "high",
        "Reference": "high",
        "Figure": "high",
        "Notes": "medium",
    },
}


def _mock_client(response: dict | list) -> GeminiClient:
    client = MagicMock(spec=GeminiClient)
    client.generate_json.return_value = response
    return client


def _first(caption, paper_text, first_tooth_id, source_pdf, client) -> ReviewRow:
    """Convenience: run extract_from_caption and return the first row."""
    rows = extract_from_caption(caption, paper_text, first_tooth_id, source_pdf, client)
    assert rows, "extract_from_caption returned an empty list"
    return rows[0]


class TestExtractFromCaption:
    def test_returns_list_of_review_rows(self):
        rows = extract_from_caption(
            caption=FAKE_CAPTION,
            paper_text=FAKE_PAPER_TEXT,
            first_tooth_id=865,
            source_pdf="fake_paper.pdf",
            client=_mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert isinstance(rows, list)
        assert all(isinstance(r, ReviewRow) for r in rows)

    def test_single_dict_response_gives_one_row(self):
        rows = extract_from_caption(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert len(rows) == 1

    def test_list_response_gives_multiple_rows(self):
        two_teeth = [FAKE_GEMINI_RESPONSE, dict(FAKE_GEMINI_RESPONSE, Figure="2B")]
        rows = extract_from_caption(
            FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(two_teeth)
        )
        assert len(rows) == 2
        assert rows[0].Tooth_ID == 865
        assert rows[1].Tooth_ID == 866

    def test_correct_tooth_id(self):
        row = _first(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert row.Tooth_ID == 865

    def test_species_extracted(self):
        row = _first(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert row.Species == "Protosqualus glickmani"

    def test_not_excluded_for_valid_species(self):
        row = _first(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert row.meta_excluded is False
        assert row.meta_exclusion_reason is None

    def test_body_length_always_needs_review(self):
        row = _first(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert row.meta_conf_Body_length == Confidence.NEEDS_REVIEW

    def test_pbdb_occurrence_always_needs_review(self):
        sneaky = dict(FAKE_GEMINI_RESPONSE)
        sneaky["confidence"] = dict(sneaky["confidence"])
        sneaky["confidence"]["PBDB_occurrence"] = "high"  # should be overridden
        row = _first(FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(sneaky))
        assert row.meta_conf_PBDB_occurrence == Confidence.NEEDS_REVIEW

    def test_excluded_when_species_has_cf(self):
        uncertain = dict(FAKE_GEMINI_RESPONSE, Species="cf. Protosqualus glickmani")
        row = _first(
            FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(uncertain)
        )
        assert row.meta_excluded is True
        assert "cf." in row.meta_exclusion_reason

    def test_excluded_when_genus_only(self):
        genus_only = dict(FAKE_GEMINI_RESPONSE, Species="Protosqualus sp.")
        row = _first(
            FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(genus_only)
        )
        assert row.meta_excluded is True

    def test_jaw_coerced_to_none_when_invalid(self):
        bad = dict(FAKE_GEMINI_RESPONSE, Jaw="ventral")
        row = _first(FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(bad))
        assert row.Jaw is None

    def test_view_coerced_to_none_when_invalid(self):
        bad = dict(FAKE_GEMINI_RESPONSE, View="dorsal")
        row = _first(FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client(bad))
        assert row.View is None

    def test_source_pdf_recorded(self):
        row = _first(
            FAKE_CAPTION,
            FAKE_PAPER_TEXT,
            865,
            "my_paper.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert row.meta_source_pdf == "my_paper.pdf"

    def test_caption_text_truncated_to_500(self):
        long_caption = "Fig. 1. " + "x" * 600
        row = _first(
            long_caption,
            FAKE_PAPER_TEXT,
            865,
            "p.pdf",
            _mock_client(FAKE_GEMINI_RESPONSE),
        )
        assert len(row.meta_caption_text) <= 500

    def test_graceful_fallback_on_empty_gemini_response(self):
        rows = extract_from_caption(
            FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", _mock_client({})
        )
        assert len(rows) == 1
        assert rows[0].Species is None
        assert rows[0].meta_excluded is True  # None species -> excluded


# review_queue integration


class TestReviewQueueIntegration:
    def test_appended_row_readable(self):
        from shark_teeth.review_queue import ReviewQueue

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            queue_path = Path(f.name)

        try:
            queue = ReviewQueue(queue_path)
            client = _mock_client(FAKE_GEMINI_RESPONSE)
            row = _first(FAKE_CAPTION, FAKE_PAPER_TEXT, 865, "p.pdf", client)
            queue.append(row)

            rows = queue.read_all()
            assert len(rows) == 1
            assert rows[0]["Species"] == "Protosqualus glickmani"
            assert rows[0]["Tooth_ID"] == "865"
        finally:
            queue_path.unlink(missing_ok=True)

    def test_next_id_increments(self):
        from shark_teeth.review_queue import ReviewQueue

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            queue_path = Path(f.name)

        try:
            queue = ReviewQueue(queue_path)
            assert queue.next_id() == 2000  # 1999 + 1

            client = _mock_client(FAKE_GEMINI_RESPONSE)
            row = _first(FAKE_CAPTION, FAKE_PAPER_TEXT, 2000, "p.pdf", client)
            queue.append(row)

            assert queue.next_id() == 2001
        finally:
            queue_path.unlink(missing_ok=True)


# Caption continuation detection (Stage A, step 4)

from shark_teeth.metadata_extractor import _is_caption_continuation


class TestCaptionContinuation:
    def test_detects_panel_continuation(self):
        # Real Sokolskyi-style continuation block
        t = (
            "M-R: Synechodus dispar. MN, anterolateral tooth (NNPM 2588-5) in "
            "M, labial and L, lingual views, layer C, Melanchyn potik."
        )
        assert _is_caption_continuation(t)

    def test_rejects_material_list(self):
        # The precision trap: prose 'Material.' section listing UNFIGURED teeth
        t = (
            "Material. Twelve complete and incomplete teeth (including NNPM "
            "2588-3 and NNPM 2588-4) from layer C, in labial view."
        )
        assert not _is_caption_continuation(t)

    def test_rejects_panel_label_as_specimen(self):
        # '(A3)' is a panel label, not a catalogue number
        t = (
            "(A3)] and their similar size. The morphology and relative size of "
            "the upper anterior teeth in labial view A-B differ."
        )
        assert not _is_caption_continuation(t)

    def test_rejects_plain_body_text(self):
        t = (
            "The teeth of this species are relatively large and show a labial "
            "crown ornamentation typical of the genus in most specimens."
        )
        assert not _is_caption_continuation(t)

    def test_rejects_caption_start(self):
        # A real 'Fig. N' block is a caption-start, handled by the base path
        t = (
            "Fig. 4. A-L: Archaeolamna striata. A-B, upper anterior tooth "
            "(NNPM 2588-20) in A, lingual and B, labial views."
        )
        assert not _is_caption_continuation(t)
