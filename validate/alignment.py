"""Pairs human and pipeline rows for the Tier 2 comparison, by specimen ID first and by
descriptive fields otherwise.

Join key (in priority order):
  1. (canonical_paper, Specimen)           — specimen ID is stable and unique
  2. (canonical_paper, Species, Position, Jaw, Side, Figure)  — fallback

Output: matched pairs, human-only (missed), pipeline-only (spurious).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz


# Paper name normalization


def canonical_paper(name: str) -> str:
    """
    Normalize a paper reference or PDF path to a stable lookup key.

    Examples
    --------
    'Halter, 1995'                                           -> 'halter_1995'
    'Halter, 1995.pdf'                                       -> 'halter_1995'
    '/full/path/to/test_materials/Halter, 1995.pdf'         -> 'halter_1995'
    'Sokolskyi & Guinot, 2021' / 'Sokolskyi and Guinot 2021'-> 'sokolskyi_guinot_2021'
    """
    import os

    s = os.path.basename(name.strip())  # discard any leading directory
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bet al\b\.?", "etal", s, flags=re.IGNORECASE)
    # Normalize connectives: '&' and 'and' both dropped
    s = re.sub(r"\band\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[&,\.;]", " ", s)
    s = re.sub(r"\s+", "_", s.strip().lower())
    return s


def _papers_match(a: str, b: str) -> bool:
    """True if two paper name strings refer to the same paper."""
    return canonical_paper(a) == canonical_paper(b)


# Specimen normalization


def _norm_specimen(s: str) -> str:
    # Strict specimen key: strip periods AND internal spaces, uppercase, so
    # formatting variants of the SAME catalogue number collapse to one string:
    #   "I.R.S.N.B. P. 6355" (extracted verbatim) == "IRSNB P.6355" (ground truth)
    #   "IRSNB P 6335"       == "IRSNB P6335"
    # Hyphenated serials stay distinct: "NNPM 2588-20" -> "NNPM2588-20" != "-21".
    # Stripping only periods would leave "IRSNB P6335" != "IRSNB P 6335" and demote
    # correct matches (8 in Halter) from exact to fuzzy.
    return s.replace(".", "").replace(" ", "").upper()


def _specimens_match(a: str, b: str) -> bool:
    """Exact (normalised) or fuzzy 90+% match."""
    if not a or not b:
        return False
    na, nb = _norm_specimen(a), _norm_specimen(b)
    if na == nb:
        return True
    return fuzz.ratio(na, nb) >= 90


# Figure normalization

_FIG_NUM_RE = re.compile(r"(\d+)")


def _norm_figure(s: str) -> str:
    """'Pl 1, fig a' -> 'pl1figa', 'Plate 2 1a' -> 'plate21a'."""
    s = s.lower().strip()
    s = re.sub(r"[\s,\.;]+", "", s)
    return s


def _figures_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    # Try all numeric subsequences
    nums_a = set(_FIG_NUM_RE.findall(a))
    nums_b = set(_FIG_NUM_RE.findall(b))
    if nums_a and nums_b and nums_a == nums_b:
        return True
    return _norm_figure(a) == _norm_figure(b)


# Per-field value normalisation for metadata agreement

_BOOL_MAP = {
    "yes": True,
    "true": "yes",
    "1": "yes",
    "no": False,
    "false": "no",
    "0": "no",
}


_AUTHOR_STRIP_RE = re.compile(r"\s*\(.*?\)\s*$")  # strip trailing "(Author Year)"
_AUTHOR_NAME_RE = re.compile(
    r"\s+[A-Z][a-z]+,?\s*\d*\s*$"
)  # strip trailing "Leriche" / "Agassiz, 1843"


def norm_field(field_name: str, val: str) -> str:
    """Normalise a field value for comparison."""
    if not isinstance(val, str):
        val = str(val) if val is not None else ""
    v = val.strip().lower()
    if field_name == "Mirrored":
        return _BOOL_MAP.get(v, v)
    if field_name == "Specimen":
        # Same aggressive normalization used during matching: strip periods,
        # internal spaces, and case so "I.R.S.N.B. P. 6355" == "IRSNB P.6355".
        return val.strip().replace(".", "").replace(" ", "").upper()
    if field_name == "Species":
        # Strip trailing author attribution: "(Agassiz)" / "Leriche" / "Agassiz, 1843"
        s = val.strip()
        s = _AUTHOR_STRIP_RE.sub("", s)
        s = _AUTHOR_NAME_RE.sub("", s)
        return s.strip().lower()
    if field_name == "Position":
        # Strip leading uncertainty markers and hyphens so "antero-lateral" ==
        # "anterolateral" and "?lateral" == "lateral".
        v = re.sub(r"^[?!]+", "", v)
        v = v.replace("-", "").replace(" ", "")
        # Orthographic variants of the same anatomical term, the pipeline extracts
        # the source spelling verbatim ("symphyseal") while GT canonicalises
        # ("symphysial"); they are the same position, not a pipeline error.
        v = v.replace("symphyseal", "symphysial")
        return v
    if field_name in ("Jaw", "Side", "View"):
        return v
    return v


# Specimen match-type helper


def _specimens_match_type(a: str, b: str) -> str | None:
    """
    Return 'exact' if normalised strings are identical, 'fuzzy' if they score
    ≥90% by rapidfuzz ratio, or None if they do not match.
    """
    if not a or not b:
        return None
    na, nb = _norm_specimen(a), _norm_specimen(b)
    if na == nb:
        return "exact"
    if fuzz.ratio(na, nb) >= 90:
        return "fuzzy"
    return None


# Confirmed-mapping loader


class ConfirmedMappingFormatError(ValueError):
    """Raised when a confirmed-mapping file uses the unsafe legacy Tooth_ID format."""


def load_confirmed_mapping(path: Path) -> list[tuple[str, str, str]]:
    """
    Load a human-confirmed mapping keyed on **paper + specimen**, NOT Tooth_ID.

    Format (tab-separated)::

        # comment lines start with #
        paper<TAB>human_specimen<TAB>pipeline_specimen[<TAB>notes]

    Returns ``[(paper_canonical, human_specimen_norm, pipeline_specimen_norm), …]``.
    Empty list if the file does not exist.

    Why specimen-keyed:  pipeline Tooth_ID is an incrementing counter reassigned on
    every re-ingest, so a Tooth_ID-keyed mapping silently rots, 34/36 rows of the
    old `confirmed_mapping.tsv` pointed at rows in the WRONG paper.  A legacy file
    (two numeric columns) is REJECTED loudly rather than loaded as poison.
    """
    from pathlib import Path as _Path

    p = _Path(path)
    if not p.exists():
        return []
    out: list[tuple[str, str, str]] = []
    with p.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = [c.strip() for c in line.split("\t")]
            # Legacy Tooth_ID format detection: first column is a bare integer.
            if parts and parts[0].isdigit():
                raise ConfirmedMappingFormatError(
                    f"{p} line {lineno}: looks like the legacy Tooth_ID format "
                    f"(numeric first column). That format is unsafe — pipeline "
                    f"Tooth_IDs are reassigned on re-ingest, so it maps teeth to the "
                    f"wrong paper. Rewrite it as: paper<TAB>human_specimen<TAB>"
                    f"pipeline_specimen."
                )
            if len(parts) < 3:
                continue
            paper, h_spec, p_spec = parts[0], parts[1], parts[2]
            if not (paper and h_spec and p_spec):
                continue
            out.append(
                (canonical_paper(paper), _norm_specimen(h_spec), _norm_specimen(p_spec))
            )
    return out


# Alignment data classes


@dataclass
class MatchedPair:
    human_tooth_id: str  # BMP number / human Tooth_ID
    pipeline_tooth_id: str
    paper: str
    join_key_type: str  # "confirmed" | "specimen-exact" | "specimen-fuzzy" | "fallback"
    human: dict
    pipeline: dict


@dataclass
class AlignmentResult:
    matched: list[MatchedPair] = field(default_factory=list)
    human_only: list[dict] = field(default_factory=list)  # missed by pipeline
    pipeline_only: list[dict] = field(default_factory=list)  # spurious
    paper_stats: dict[str, dict] = field(default_factory=dict)
    has_confirmed_mapping: bool = False

    # Filtering by match method

    def pairs_by_method(self, *methods: str) -> list[MatchedPair]:
        return [p for p in self.matched if p.join_key_type in methods]

    def method_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p in self.matched:
            counts[p.join_key_type] = counts.get(p.join_key_type, 0) + 1
        return counts

    # Headline metrics

    def _headline_matched(self) -> list[MatchedPair]:
        """Pairs that count toward headline recall/precision, RELIABLE pairs only:
        human-confirmed plus specimen-exact.

        Fuzzy (>=90% ratio) and fallback pairs are deliberately excluded: on serial
        catalogue numbers the fuzzy rule fires between *different* teeth, so counting
        them inflates recall (the shipped harness reported 42.5% this way). They are
        still reported separately in the breakdown, and they remain in the recall /
        precision DENOMINATORS below (as matched-but-not-reliable), so excluding them
        from the numerator lowers the score rather than hiding those teeth.
        """
        return self.pairs_by_method("confirmed", "specimen-exact")

    def recall(self) -> float:
        # reliable matches / all human ground-truth rows
        n = len(self._headline_matched())
        denom = len(self.matched) + len(self.human_only)
        return n / denom if denom > 0 else float("nan")

    def precision(self) -> float:
        # reliable matches / all pipeline rows considered
        n = len(self._headline_matched())
        denom = len(self.matched) + len(self.pipeline_only)
        return n / denom if denom > 0 else float("nan")

    # Convenience aliases

    def algorithm_pairs(self) -> list[MatchedPair]:
        """All algorithm-derived pairs (not from confirmed mapping)."""
        return self.pairs_by_method("specimen-exact", "specimen-fuzzy", "fallback")

    def fallback_pairs(self) -> list[MatchedPair]:
        return self.pairs_by_method("fallback")


# Alignment logic


def align(
    human_rows: list[dict],
    pipeline_rows: list[dict],
    target_papers: list[str] | None = None,
    confirmed_mapping: list[tuple[str, str, str]] | None = None,
) -> AlignmentResult:
    """
    Parameters
    ----------
    human_rows        : rows from ground_truth.tsv
    pipeline_rows     : rows from queue.db for the test papers
    target_papers     : canonical paper names to include (None = all)
    confirmed_mapping : list of (paper_canonical, human_specimen_norm,
                        pipeline_specimen_norm) from load_confirmed_mapping().
                        Resolved by paper+specimen, human and pipeline rows are
                        looked up WITHIN the same paper, so a confirmed pair can
                        never cross papers. Tagged 'confirmed' and counted as
                        reliable in the headline.
    """
    result = AlignmentResult(has_confirmed_mapping=bool(confirmed_mapping))

    if target_papers:
        pipeline_rows = [
            r
            for r in pipeline_rows
            if canonical_paper(r.get("meta_source_pdf", "")) in target_papers
        ]

    # Group by canonical paper
    human_by_paper: dict[str, list[dict]] = {}
    for r in human_rows:
        k = canonical_paper(r.get("Reference", ""))
        human_by_paper.setdefault(k, []).append(r)

    pipeline_by_paper: dict[str, list[dict]] = {}
    for r in pipeline_rows:
        k = canonical_paper(r.get("meta_source_pdf", ""))
        pipeline_by_paper.setdefault(k, []).append(r)

    # Resolve confirmed pairs by (paper, specimen). Both rows are drawn from the
    # SAME paper's rows, so a confirmed pair is paper-consistent by construction,
    # no cross-paper poisoning possible.
    confirmed_h_ids: set[str] = set()
    confirmed_p_ids: set[str] = set()
    if confirmed_mapping:
        n_skipped = 0
        for paper_c, h_spec, p_spec in confirmed_mapping:
            h_row = next(
                (
                    r
                    for r in human_by_paper.get(paper_c, [])
                    if _norm_specimen(r.get("Specimen", "") or "") == h_spec
                ),
                None,
            )
            p_row = next(
                (
                    r
                    for r in pipeline_by_paper.get(paper_c, [])
                    if _norm_specimen(r.get("Specimen", "") or "") == p_spec
                ),
                None,
            )
            if h_row is None or p_row is None:
                n_skipped += 1
                continue  # specimen not found in this paper, skip
            result.matched.append(
                MatchedPair(
                    human_tooth_id=str(h_row.get("Tooth_ID", "")),
                    pipeline_tooth_id=str(p_row.get("Tooth_ID", "")),
                    paper=paper_c,
                    join_key_type="confirmed",
                    human=h_row,
                    pipeline=p_row,
                )
            )
            confirmed_h_ids.add(str(h_row.get("Tooth_ID", "")))
            confirmed_p_ids.add(str(p_row.get("Tooth_ID", "")))
        if n_skipped:
            import logging

            logging.getLogger(__name__).warning(
                "confirmed mapping: %d/%d pairs could not be resolved to rows "
                "(specimen not found in the named paper)",
                n_skipped,
                len(confirmed_mapping),
            )

    all_papers = set(human_by_paper) | set(pipeline_by_paper)
    paper_matched: dict[str, list[MatchedPair]] = {p: [] for p in all_papers}
    paper_h_only: dict[str, list[dict]] = {p: [] for p in all_papers}
    paper_p_only: dict[str, list[dict]] = {p: [] for p in all_papers}

    for paper in sorted(all_papers):
        hrows = [
            r
            for r in human_by_paper.get(paper, [])
            if str(r.get("Tooth_ID", "")) not in confirmed_h_ids
        ]
        prows = [
            r
            for r in pipeline_by_paper.get(paper, [])
            if str(r.get("Tooth_ID", "")) not in confirmed_p_ids
        ]
        matched, h_only, p_only = _align_paper(hrows, prows, paper)
        paper_matched[paper] = matched
        paper_h_only[paper] = h_only
        paper_p_only[paper] = p_only
        result.matched.extend(matched)
        result.human_only.extend(h_only)
        result.pipeline_only.extend(p_only)

    # Build per-paper stats (confirmed + algorithm matches combined)
    conf_by_paper: dict[str, list[MatchedPair]] = {}
    for mp in result.matched:
        if mp.join_key_type == "confirmed":
            conf_by_paper.setdefault(mp.paper, []).append(mp)

    for paper in sorted(all_papers):
        conf = conf_by_paper.get(paper, [])
        alg = paper_matched.get(paper, [])
        h_only = paper_h_only.get(paper, [])
        p_only = paper_p_only.get(paper, [])
        n_total_human = len(human_by_paper.get(paper, []))
        n_total_pipeline = len(pipeline_by_paper.get(paper, []))
        result.paper_stats[paper] = {
            "human": n_total_human,
            "pipeline": n_total_pipeline,
            "matched": len(conf) + len(alg),
            "confirmed": len(conf),
            "specimen_exact": sum(
                1 for p in alg if p.join_key_type == "specimen-exact"
            ),
            "specimen_fuzzy": sum(
                1 for p in alg if p.join_key_type == "specimen-fuzzy"
            ),
            "fallback": sum(1 for p in alg if p.join_key_type == "fallback"),
            "missed": len(h_only),
            "spurious": len(p_only),
        }

    return result


def _align_paper(
    hrows: list[dict],
    prows: list[dict],
    paper: str,
) -> tuple[list[MatchedPair], list[dict], list[dict]]:
    """Align human rows to pipeline rows for one paper (algorithm-only)."""
    matched: list[MatchedPair] = []
    used_p: set[int] = set()
    used_h: set[int] = set()

    # Pass 1: specimen-based match. Resolve ALL exact matches first, THEN fuzzy on
    # what remains, so a fuzzy hit can never consume a pipeline row that an exact
    # human should have claimed. (The old single pass broke on the first match of
    # either kind, so on serial catalogue numbers fuzzy cannibalised exact pairs
    # and the report showed 0 exact where 9 existed.)
    for want in ("exact", "fuzzy"):
        for hi, h in enumerate(hrows):
            if hi in used_h:
                continue
            h_spec = (h.get("Specimen") or "").strip()
            if not h_spec:
                continue
            for pi, p in enumerate(prows):
                if pi in used_p:
                    continue
                p_spec = (p.get("Specimen") or "").strip()
                if _specimens_match_type(h_spec, p_spec) == want:
                    matched.append(
                        MatchedPair(
                            human_tooth_id=str(h.get("Tooth_ID", "")),
                            pipeline_tooth_id=str(p.get("Tooth_ID", "")),
                            paper=paper,
                            join_key_type=f"specimen-{want}",
                            human=h,
                            pipeline=p,
                        )
                    )
                    used_h.add(hi)
                    used_p.add(pi)
                    break

    # Pass 2: fallback (Species + Position + Jaw + Side + Figure)
    for hi, h in enumerate(hrows):
        if hi in used_h:
            continue
        h_key = (
            (h.get("Species") or "").strip().lower(),
            (h.get("Position") or "").strip().lower(),
            (h.get("Jaw") or "").strip().lower(),
            (h.get("Side") or "").strip().lower(),
        )
        h_fig = (h.get("Figure") or "").strip()
        for pi, p in enumerate(prows):
            if pi in used_p:
                continue
            p_key = (
                (p.get("Species") or "").strip().lower(),
                (p.get("Position") or "").strip().lower(),
                (p.get("Jaw") or "").strip().lower(),
                (p.get("Side") or "").strip().lower(),
            )
            if h_key != p_key or any(x == "" for x in h_key):
                continue
            p_fig = (p.get("Figure") or "").strip()
            if not _figures_match(h_fig, p_fig):
                continue
            matched.append(
                MatchedPair(
                    human_tooth_id=str(h.get("Tooth_ID", "")),
                    pipeline_tooth_id=str(p.get("Tooth_ID", "")),
                    paper=paper,
                    join_key_type="fallback",
                    human=h,
                    pipeline=p,
                )
            )
            used_h.add(hi)
            used_p.add(pi)
            break

    h_only = [h for hi, h in enumerate(hrows) if hi not in used_h]
    p_only = [p for pi, p in enumerate(prows) if pi not in used_p]
    return matched, h_only, p_only


# Metadata field agreement

_COMPARE_FIELDS = [
    "Species",
    "Position",
    "Jaw",
    "Side",
    "View",
    "Mirrored",
    "PBDB_occurrence",
    "Specimen",
]


@dataclass
class FieldAgreement:
    field: str
    n_compared: int = 0
    n_agree: int = 0
    disagreements: list[dict] = field(
        default_factory=list
    )  # {"human": v, "pipeline": v, "tooth": id}

    def rate(self) -> float:
        return self.n_agree / self.n_compared if self.n_compared > 0 else float("nan")


def compute_metadata_agreement(
    matched: list[MatchedPair],
    fields: list[str] | None = None,
    methods: set[str] | None = None,
) -> dict[str, FieldAgreement]:
    """
    Parameters
    ----------
    methods : if set, only include pairs whose join_key_type is in this set.
              Use ``{"confirmed"}`` when a confirmed mapping is loaded so that
              agreement stats are computed only on verified pairs.
    """
    if fields is None:
        fields = _COMPARE_FIELDS
    if methods is not None:
        matched = [p for p in matched if p.join_key_type in methods]
    agreements: dict[str, FieldAgreement] = {f: FieldAgreement(field=f) for f in fields}

    for pair in matched:
        for f in fields:
            h_val = norm_field(f, pair.human.get(f, ""))
            p_val = norm_field(f, pair.pipeline.get(f, ""))
            if not h_val and not p_val:
                continue  # both empty -> skip
            ag = agreements[f]
            ag.n_compared += 1
            if h_val == p_val:
                ag.n_agree += 1
            else:
                if len(ag.disagreements) < 50:
                    ag.disagreements.append(
                        {
                            "human_tooth": pair.human_tooth_id,
                            "pipeline_tooth": pair.pipeline_tooth_id,
                            "human": h_val,
                            "pipeline": p_val,
                        }
                    )

    return agreements
