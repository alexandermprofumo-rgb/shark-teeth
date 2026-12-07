"""Tests the calibrated Tier 2 alignment of human and pipeline rows."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from validate.alignment import (
    _norm_specimen,
    align,
    load_confirmed_mapping,
    ConfirmedMappingFormatError,
)

PAPER = "Vullo, 2005"
SRC = "vullo, 2005.pdf"


def _h(tid, spec, species="Squalicorax", fig="1"):
    return {
        "Tooth_ID": str(tid),
        "Specimen": spec,
        "Species": species,
        "Reference": PAPER,
        "Figure": fig,
        "Position": "",
        "Jaw": "",
        "Side": "",
    }


def _p(tid, spec, species="Squalicorax", fig="1"):
    return {
        "Tooth_ID": str(tid),
        "Specimen": spec,
        "Species": species,
        "meta_source_pdf": SRC,
        "Figure": fig,
        "Position": "",
        "Jaw": "",
        "Side": "",
    }


def test_strict_norm_collapses_spaces_and_periods():
    assert _norm_specimen("I.R.S.N.B. P. 6355") == _norm_specimen("IRSNB P.6355")
    assert _norm_specimen("IRSNB P 6335") == _norm_specimen("IRSNB P6335")
    # serials stay distinct
    assert _norm_specimen("NNPM 2588-20") != _norm_specimen("NNPM 2588-21")


def test_space_variant_is_exact_not_fuzzy():
    """The Halter demotion: 'IRSNB P6335' vs 'IRSNB P 6335' must be exact."""
    al = align([_h(1, "IRSNB P6335")], [_p(9, "IRSNB P 6335")])
    assert len(al.matched) == 1
    assert al.matched[0].join_key_type == "specimen-exact"


def test_exact_preferred_over_fuzzy():
    """A human with an exact partner must not be cannibalised by a fuzzy hit."""
    humans = [_h(1, "PIL 20")]
    # fuzzy candidate (PIL 21) listed first, exact (PIL 20) second
    pipe = [_p(8, "PIL 21"), _p(9, "PIL 20")]
    al = align(humans, pipe)
    kinds = {m.human_tooth_id: m.join_key_type for m in al.matched}
    assert kinds["1"] == "specimen-exact"
    assert al.matched[0].pipeline_tooth_id == "9"


def test_fuzzy_excluded_from_headline_recall():
    # one exact pair, one fuzzy pair, one missed human
    humans = [_h(1, "PIL 20"), _h(2, "NNPM 2588-20"), _h(3, "ZZZ 999")]
    pipe = [_p(9, "PIL 20"), _p(10, "NNPM 2588-21")]
    al = align(humans, pipe)
    mc = al.method_counts()
    assert mc.get("specimen-exact") == 1
    assert mc.get("specimen-fuzzy") == 1
    # reliable = 1 exact; denom = matched(2) + human_only(1) = 3
    assert al.recall() == pytest.approx(1 / 3)
    # precision denom = matched(2) + pipeline_only(0) = 2
    assert al.precision() == pytest.approx(1 / 2)


def test_confirmed_mapping_paper_specimen(tmp_path):
    f = tmp_path / "map.tsv"
    f.write_text("vullo_2005\tMSH 13\tMSH 1\tOCR variant\n")
    m = load_confirmed_mapping(f)
    assert m == [("vullo_2005", "MSH13", "MSH1")]
    al = align([_h(1, "MSH 13")], [_p(9, "MSH 1")], confirmed_mapping=m)
    assert al.has_confirmed_mapping
    assert al.matched[0].join_key_type == "confirmed"
    # confirmed counts as reliable in headline
    assert al.recall() == pytest.approx(1.0)


def test_legacy_toothid_mapping_rejected(tmp_path):
    f = tmp_path / "legacy.tsv"
    f.write_text("# comment\n1085\t4102\tspecimen-fuzzy\n")
    with pytest.raises(ConfirmedMappingFormatError):
        load_confirmed_mapping(f)
