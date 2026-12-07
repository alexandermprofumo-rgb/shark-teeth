"""Finds tooth figure captions in a paper with Gemini and turns each into a draft row of
species, locality, age and reference.

Pipeline per paper:
  1. Extract full text + spatial blocks via pymupdf
  2. Detect figure captions with regex on text blocks
  3. Ask Gemini Flash-Lite which captions describe tooth images
  4. For each tooth caption, ask Gemini Flash to extract structured metadata
  5. Apply exclusion rules (pure Python, no extra API call)
  6. Write ReviewRows to the queue

Exclusion rules (species flagged, not silently dropped):
  cf. / aff. / ex gr.  — uncertain identification
  sp. / indet.         — genus-only or indeterminate
  ? prefix on genus    — uncertain genus
  sensu                — taxonomic qualifier
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf as fitz

from pydantic import ValidationError

from shark_teeth.gemini_client import GeminiClient, FLASH_LITE
from shark_teeth.review_queue import ReviewQueue
from shark_teeth.schema import (
    ClassificationResponse,
    Confidence,
    ExtractionResult,
    ReviewRow,
)

log = logging.getLogger(__name__)

# Exclusion patterns

_EXCLUSION_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bcf\.\s", re.IGNORECASE), "uncertain identification (cf.)"),
    (re.compile(r"\baff\.\s", re.IGNORECASE), "uncertain identification (aff.)"),
    (re.compile(r"\bex\.?\s+gr\.", re.IGNORECASE), "uncertain identification (ex gr.)"),
    # Open-nomenclature "Genus sp." -> exclude, but NOT "sp. nov."/"sp. n." which
    # mark a validly-NAMED new species (e.g. "Cretalamna sarcoportheta sp. nov.").
    (
        re.compile(r"\bsp\.(?!\s*(?:nov|n)\b)", re.IGNORECASE),
        "genus-only identification (sp.)",
    ),
    (
        re.compile(r"\bfam\.\s+indet\b", re.IGNORECASE),
        "family-level indeterminate",
    ),  # before generic indet.
    (re.compile(r"\bindet\.", re.IGNORECASE), "indeterminate identification (indet.)"),
    (re.compile(r"^\s*\?", re.IGNORECASE), "uncertain genus (? prefix)"),
    (re.compile(r"\bsensu\b", re.IGNORECASE), "taxonomic qualifier (sensu)"),
]

# Genera whose teeth are NOT true teeth (rostral denticles on saws, etc.)
# and must never enter the dataset regardless of identification certainty.
_ROSTRAL_GENERA: frozenset[str] = frozenset(
    {
        "pristis",  # sawfishes, rostral denticles, not teeth
        "pristiodon",  # fossil sawfishes
        "ischyrhiza",  # fossil sawfishes
        "pristiophorus",  # sawsharks, rostral denticles
        "pliotrema",  # sixgill sawsharks
    }
)


def check_exclusion(species: str | None) -> tuple[bool, str | None]:
    """
    Return (excluded, reason).
    A None or blank species name is itself flagged.
    """
    if not species or not species.strip():
        return True, "species name missing"
    genus = species.strip().split()[0].lower().rstrip("?")
    if genus in _ROSTRAL_GENERA:
        return True, f"rostral denticle, not a true tooth ({genus})"
    for pattern, reason in _EXCLUSION_RULES:
        if pattern.search(species):
            return True, reason
    return False, None


# Caption detection

# Matches the start of a figure / plate caption block.
# "Abb." (Abbildung) and "Taf." (Tafel) are German equivalents of Fig./Plate
# needed for papers like Thies 1981.
_CAP_START = re.compile(
    r"^(?:Fig(?:ure)?s?\.?\s*\d|Pl(?:ate)?s?\.?\s*\d|Abb\.?\s*\d|Taf\.?\s*\d)",
    re.IGNORECASE,
)

# Pulls the short label from the beginning of a caption string
_CAP_LABEL = re.compile(
    r"("
    r"(?:Fig(?:ure)?s?\.?\s*\d+(?:\s*[A-Za-z–\-])?)"
    r"|(?:Pl(?:ate)?s?\.?\s*\d+(?:\s*,?\s*[Ff]ig\.?\s*\d+(?:\s*[A-Za-z])?)?)"
    r"|(?:Abb\.?\s*\d+(?:\s*[A-Za-z–\-])?)"
    r"|(?:Taf\.?\s*\d+(?:\s*,?\s*[Ff]ig\.?\s*\d+(?:\s*[A-Za-z])?)?)"
    r")",
    re.IGNORECASE,
)


# Caption-continuation detection
# Long multi-panel figure captions are split by the PDF into several text blocks.
# Only the first block starts with "Fig. N"; the continuation blocks (panels
# "M-R, … tooth (NNPM 2588-5) in M, labial …") start with a panel range or a
# species name, so the caption regex misses them and their FIGURED teeth never
# reach the extractor. This recovers those blocks WITHOUT pulling in prose
# "Material."/"Description." lists (which describe many UNFIGURED specimens, the
# precision trap), by requiring the block to look like a panel-level caption.

_VIEW_WORD = re.compile(
    r"\b(labial|lingual|anterior|posterior|occlusal|basal|lateral|mesial|distal)\b",
    re.IGNORECASE,
)
# A catalogue number in parentheses, e.g. "(NNPM 2588-5)", "(IRSNB P. 6355)",
# "(LO 6723)". Requires a 2+ letter museum acronym so panel labels like "(A3)"
# or "(B12)" are NOT mistaken for specimens.
_PAREN_SPECIMEN = re.compile(r"\([A-Z]{2,}[A-Za-z.\-\s]{0,12}\d[\d\-/]*\)")
# A sub-panel label / range: "M-R,", "A′-D′", "A0-B0", "K-L,", a capital letter
# (optionally primed) at a panel boundary.
_SUBPANEL = re.compile(r"\b[A-Z][′'0]?\s*[-–eE]\s*[A-Z][′'0]?\b|\b[A-Z][′'0]?\s*,\s")
# Blocks that begin a prose systematics section, never treat these as captions;
# they list unfigured material and would wreck precision if ingested.
_SECTION_HEADING = re.compile(
    r"^\s*(Material|Diagnosis|Description|Remarks|Discussion|Occurrence|Distribution|"
    r"Etymology|Holotyp|Paratyp|Referred|Type|Order|Family|Genus|Suborder|"
    r"Superfamily|Subfamily|Class|Cohort)\b",
    re.IGNORECASE,
)


def _is_caption_continuation(text: str) -> bool:
    """True if a non-caption-start block looks like a panel-level figure-caption
    continuation (panel range + view + parenthesised specimen), and NOT a prose
    systematics heading."""
    if len(text) < 30:
        return False
    if _CAP_START.match(text) or _SECTION_HEADING.match(text):
        return False
    return bool(
        _VIEW_WORD.search(text)
        and _PAREN_SPECIMEN.search(text)
        and _SUBPANEL.search(text)
    )


def find_captions(doc: fitz.Document, include_continuations: bool = True) -> list[dict]:
    """
    Extract all figure/plate captions from a pymupdf Document.

    Returns a list of dicts: {index, label, text, page}.

    When ``include_continuations`` is True, panel-level continuation blocks of a
    long multi-block figure caption are also returned (label "(cont.)"), so the
    figured teeth described only in those blocks reach the extractor. Prose
    "Material."/"Description." blocks are excluded, see _is_caption_continuation.
    """
    captions: list[dict] = []
    for page_num, page in enumerate(doc):
        # get_text("blocks") returns (x0,y0,x1,y1, text, block_no, block_type)
        for block in page.get_text("blocks"):
            text: str = block[4].strip()
            is_start = bool(_CAP_START.match(text)) and len(text) >= 30
            is_cont = (
                include_continuations
                and not is_start
                and _is_caption_continuation(text)
            )
            if not (is_start or is_cont):
                continue
            if is_start:
                label_m = _CAP_LABEL.match(text)
                label = label_m.group(1).strip() if label_m else text[:20]
            else:
                label = "(cont.)"
            captions.append(
                {
                    "index": len(captions),
                    "label": label,
                    "text": text,
                    "page": page_num + 1,
                    "is_continuation": is_cont,
                }
            )
    return captions


# Caption classification

_CLASSIFY_SYSTEM = "You are a scientific assistant. Return ONLY valid JSON, no prose."

_CLASSIFY_PROMPT_TMPL = """\
These are figure captions from a scientific paper on sharks or fossil sharks.
Identify which captions describe images of shark teeth (labial/lingual views,
SEM images, drawings of individual teeth). Exclude maps, phylogenies, graphs,
histograms, stratigraphic columns, and whole-body photos.

Return JSON: {{"tooth_indices": [list of 0-based indices]}}

Captions:
{caption_list}
"""


def classify_captions(
    captions: list[dict],
    client: GeminiClient,
) -> list[dict]:
    """Return the subset of captions that Gemini judges to show tooth images."""
    if not captions:
        return []

    caption_list = "\n".join(
        f"[{c['index']}] {c['label']} — {c['text'][:200]}" for c in captions
    )
    prompt = _CLASSIFY_PROMPT_TMPL.format(caption_list=caption_list)
    raw = client.generate_json(
        prompt, model=FLASH_LITE, system_instruction=_CLASSIFY_SYSTEM
    )

    try:
        result = ClassificationResponse.model_validate(raw)
        tooth_set = set(result.tooth_indices)
    except ValidationError:
        log.warning(
            "Caption classification parse failed; returning all captions as candidates"
        )
        return captions

    filtered = [c for c in captions if c["index"] in tooth_set]
    log.info(
        "Caption classification: %d/%d captions selected as teeth",
        len(filtered),
        len(captions),
    )
    return filtered


# Metadata extraction

_EXTRACT_SYSTEM = """\
You are a paleontology research assistant digitizing shark tooth data from scientific papers.

CRITICAL GROUPING RULE: return one object per PHYSICAL TOOTH SPECIMEN.
Do NOT produce one object per view or per sub-panel. If sub-figures A, B, C, D all show
different views of the SAME physical tooth, that is ONE object, not four.
Only create separate objects when the caption describes genuinely distinct tooth specimens.

Return a JSON **array** — one object per physical tooth specimen, even if there is only one.

SPECIMEN BINDING RULE: The Specimen catalog number must be the one explicitly stated IN
ASSOCIATION WITH that tooth's sub-figure labels. Example: if the caption says
"A-B: Genus species (COLL 12) in labial and lingual views. C-D: another tooth (COLL 13)
in labial and lingual views", then:
  - object 1: Specimen="COLL 12", Figure="A, B"
  - object 2: Specimen="COLL 13", Figure="C, D"
Do NOT carry a specimen number from one sub-group to another sub-group.

ASSOCIATED-SET RULE: An "associated tooth set", "dentition", "tooth row", or "reconstructed
dentition" figure often gives ONE shared catalogue number for the whole set, then figures its
individual teeth as separate lettered panels distinguished by jaw POSITION. Each such position
panel is a DISTINCT physical tooth — return one object per panel letter, NOT one object for the
whole set. The shared catalogue number is the set's number; copy it to every tooth's Specimen.
Example: "Associated tooth set of Genus species (COLL 99). A-C, anterior teeth; D-E, lateral
teeth (for each tooth, bottom = lingual view, top = labial view)" →
  - object 1: Specimen="COLL 99", Position="anterior", Figure="A", View="lingual, labial"
  - object 2: Specimen="COLL 99", Position="anterior", Figure="B", View="lingual, labial"
  - object 3: Specimen="COLL 99", Position="anterior", Figure="C", View="lingual, labial"
  - object 4: Specimen="COLL 99", Position="lateral",  Figure="D", View="lingual, labial"
  - object 5: Specimen="COLL 99", Position="lateral",  Figure="E", View="lingual, labial"
Here "bottom = lingual, top = labial" is a per-panel two-view convention (both views of the SAME
tooth stacked vertically) — it does NOT merge the distinct A–E teeth into one object.
This rule OVERRIDES the grouping rule only when panels denote different teeth/positions of one
associated set; genuine "A–D = four views of a single tooth" captions still collapse to one object.

Field rules for each object:
- Species: full binomial or trinomial (Genus [subgenus] species [subspecies]).
  Write exactly as in source.
- Individual_ID: null (leave for human judgment).
- Specimen: museum catalog number associated with THIS tooth's sub-figures only
  (e.g. "COLL-VU 1", "NHMUK P 12345"). Null if not stated.
- PBDB_occurrence: null (determined externally).
- Number: tooth number within a set, as written.
- Position: tooth position in jaw (e.g. "symphysial", "anterior", "lateral", "posterior").
  Write exactly as in source — do not normalise hyphens or abbreviations.
- Jaw: "upper" or "lower" — null if not stated.
- Side: "left" or "right" — null if not stated.
- Sex: sex of the individual — null if not stated.
- Body_length: numeric mm value only; convert cm→×10, m→×1000; null if absent.
- Length_type: e.g. "total length", "stretched total length" — null if absent.
- View: LIST EVERY anatomical view in which THIS tooth is figured, comma-separated,
  using only "labial", "lingual", "anterior", "posterior". Do NOT collapse to one and do
  NOT reorder by importance — just list all faces the caption shows for this tooth.
  Examples:
    "PIL 19, upper lateral tooth in lingual (A) and labial (B) views" → View = "lingual, labial"
    "M, CLD 47, lateral tooth in lingual view"                        → View = "lingual"
  The single primary view is chosen downstream by priority. Return null only if the
  caption states no labial/lingual/anterior/posterior view for this tooth.
- Mirrored: do NOT output this. It is not a caption fact — it records whether the
  pipeline or a human later flips the image so the crown tip faces left, and is set
  from the actual flip, never inferred from text. Always leave it null.
- Reference: "Author(s) year" format (e.g. "Adnet et al. 2008").
- Figure: comma-separated list of ALL sub-figure labels for this physical tooth
  (e.g., "4A, 4B, 4C, 4D" when A–D are different views of the same tooth;
   "4A" when only one sub-panel shows this tooth).
- Notes: any other relevant info (cross-references, remarks).
- confidence: object with same keys; value is "high"/"medium"/"low"/"needs_review".
  Body_length and PBDB_occurrence must always be "needs_review".

Return ONLY the JSON array. No prose, no markdown.
"""

_EXTRACT_PROMPT_TMPL = """\
Extract shark tooth metadata from the caption below.
Return a JSON array with one object per tooth described.

--- Paper context (excerpt) ---
{context}

--- Figure caption ---
{caption}
"""


# Taxonomic-authorship annotations that follow (not replace) a valid name:
# "sp. nov.", "sp. n.", "gen. et sp. nov.", "gen. nov.", "comb. nov.", "nov. sp.".
# The describing paper writes them after the binomial ("Cretalamna sarcoportheta
# sp. nov."); they are not part of the species name and must be stripped so the
# Species field holds a clean binomial and does not trip the open-nomenclature
# "sp." exclusion.
_SPECIES_ANNOTATION = re.compile(
    r"\b(?:gen\.\s*(?:et\s*)?)?(?:sp\.|comb\.)\s*(?:nov\.?|n\.)"
    r"|\bnov\.?\s*(?:gen\.|sp\.)"
    r"|\bgen\.\s*nov\.?",
    re.IGNORECASE,
)


def _normalize_species(species: str | None) -> str | None:
    """Strip trailing new-taxon annotations ('sp. nov.', 'gen. et sp. nov.', …)
    from a species string, leaving the bare name. Returns the input unchanged
    when no annotation is present."""
    if not species:
        return species
    cleaned = _SPECIES_ANNOTATION.sub("", species)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return cleaned or species


def _result_to_review_row(
    result: ExtractionResult,
    tooth_id: int,
    source_pdf: str,
    caption: str,
) -> ReviewRow:
    """Convert a validated ExtractionResult into a ReviewRow."""
    conf = result.confidence
    conf.PBDB_occurrence = Confidence.NEEDS_REVIEW
    conf.Body_length = Confidence.NEEDS_REVIEW
    # Mirrored is now a factual flip-state record (always "No" at draft), not an
    # inferred field, so it is high-confidence rather than needing model review.
    conf.Mirrored = Confidence.HIGH
    result.Species = _normalize_species(result.Species)
    excluded, exclusion_reason = check_exclusion(result.Species)

    _VALID_VIEWS = ("labial", "lingual", "anterior", "posterior")
    _VIEW_RANK = {"labial": 0, "lingual": 1, "anterior": 2, "posterior": 3}
    raw_view = result.View
    # Gemini sometimes returns comma-separated multi-view strings ("lingual, labial")
    # when a caption shows both faces of the same tooth. Pick the highest-PRIORITY
    # valid view (labial > lingual > anterior > posterior), the convention the human
    # digitizers follow (GT is 86% labial, 100% labial for Sokolskyi), rather than
    # whichever face happens to be listed first.
    if raw_view:
        parts = [v.strip().lower() for v in re.split(r"[,/\s]+", raw_view) if v.strip()]
        valid = [v for v in parts if v in _VALID_VIEWS]
        if valid:
            raw_view = min(valid, key=lambda v: _VIEW_RANK[v])
        else:
            raw_view = parts[0] if parts else None
    if not excluded and raw_view and raw_view not in _VALID_VIEWS:
        excluded = True
        exclusion_reason = f"view not in scope ({raw_view})"
    stored_view = raw_view if raw_view and raw_view in _VALID_VIEWS else None

    # Split a jaw prefix out of Position: the extractor sometimes packs the whole
    # "upper lateral" into Position and leaves Jaw blank, whereas the schema keeps
    # Jaw and Position separate (human GT does too). Move a leading upper/lower into
    # Jaw (when Jaw isn't already set) and strip it from Position. This repairs both
    # fields at once, e.g. Position "upper lateral", Jaw "" -> Position "lateral",
    # Jaw "upper".
    _position = result.Position
    _jaw = result.Jaw
    if _position:
        _m = re.match(r"^\s*(upper|lower)\s+(.+)$", _position, re.IGNORECASE)
        if _m:
            if not (_jaw and str(_jaw).strip()):
                _jaw = _m.group(1).lower()
            _position = _m.group(2).strip()

    return ReviewRow(
        Tooth_ID=tooth_id,
        Individual_ID=result.Individual_ID,
        Species=result.Species,
        Specimen=result.Specimen,
        PBDB_occurrence=result.PBDB_occurrence,
        Number=result.Number,
        Position=_position,
        Jaw=_jaw if _jaw in ("upper", "lower") else None,
        Side=result.Side if result.Side in ("left", "right") else None,
        Sex=result.Sex,
        Body_length=result.Body_length,
        Length_type=result.Length_type,
        View=stored_view,
        # Mirrored is a factual record of an applied horizontal flip, not an
        # extracted/guessed field. A freshly drafted crop is unflipped -> "No".
        # It becomes "Yes" only when the pipeline or the human actually flips it.
        Mirrored="No",
        Reference=result.Reference,
        Figure=result.Figure,
        Notes=result.Notes,
        meta_excluded=excluded,
        meta_exclusion_reason=exclusion_reason,
        meta_source_pdf=source_pdf,
        meta_caption_text=caption[:500],
        meta_conf_Species=conf.Species,
        meta_conf_Individual_ID=conf.Individual_ID,
        meta_conf_Specimen=conf.Specimen,
        meta_conf_PBDB_occurrence=conf.PBDB_occurrence,
        meta_conf_Number=conf.Number,
        meta_conf_Position=conf.Position,
        meta_conf_Jaw=conf.Jaw,
        meta_conf_Side=conf.Side,
        meta_conf_Sex=conf.Sex,
        meta_conf_Body_length=conf.Body_length,
        meta_conf_Length_type=conf.Length_type,
        meta_conf_View=conf.View,
        meta_conf_Mirrored=conf.Mirrored,
        meta_conf_Reference=conf.Reference,
        meta_conf_Figure=conf.Figure,
        meta_conf_Notes=conf.Notes,
    )


def extract_from_caption(
    caption: str,
    paper_text: str,
    first_tooth_id: int,
    source_pdf: str,
    client: GeminiClient,
    cache=None,
) -> list[ReviewRow]:
    """
    Extract one or more ReviewRows from a single figure caption.

    A caption may describe multiple teeth (sub-figures A, B, C…).
    Returns a list, callers must account for variable length.

    Parameters
    ----------
    caption:        The caption text for this figure.
    paper_text:     Full text of the paper (used as context).
    first_tooth_id: Tooth_ID assigned to the first tooth; subsequent teeth
                    get first_tooth_id+1, +2, etc.
    source_pdf:     Path/name of the source PDF.
    client:         GeminiClient instance.
    cache:          Optional VisionCache; caches raw Gemini response by caption hash.
    """
    context = paper_text[:3000].replace("\n", " ")

    _EXTRACT_VERSION = b"v7"  # bump when prompt changes to invalidate cached results
    if cache is not None:
        from shark_teeth.vision_cache import compound_hash

        content_hash = compound_hash(
            caption.encode(), context.encode(), _EXTRACT_VERSION
        )
        cached_items = cache.get(content_hash, "extract_caption")
        if cached_items is not None:
            log.debug("Cache hit for extract_caption")
            items = cached_items
        else:
            prompt = _EXTRACT_PROMPT_TMPL.format(context=context, caption=caption)
            raw = client.generate_json(
                prompt, model=FLASH_LITE, system_instruction=_EXTRACT_SYSTEM
            )
            items = (
                [raw]
                if isinstance(raw, dict)
                else (raw if isinstance(raw, list) else [{}])
            )
            cache.put(content_hash, "extract_caption", items)

    else:
        prompt = _EXTRACT_PROMPT_TMPL.format(context=context, caption=caption)
        raw = client.generate_json(
            prompt, model=FLASH_LITE, system_instruction=_EXTRACT_SYSTEM
        )
        items = (
            [raw] if isinstance(raw, dict) else (raw if isinstance(raw, list) else [{}])
        )

    rows: list[ReviewRow] = []
    for offset, item in enumerate(items):
        try:
            result = ExtractionResult.model_validate(item)
        except Exception as exc:
            log.warning(
                "ExtractionResult validation failed for item %d (%s); using defaults",
                offset,
                exc,
            )
            result = ExtractionResult()
        rows.append(
            _result_to_review_row(result, first_tooth_id + offset, source_pdf, caption)
        )

    return rows


def process_paper(
    pdf_path: str | Path,
    client: GeminiClient,
    queue: ReviewQueue,
) -> list[ReviewRow]:
    """
    Full pipeline for one paper:
      1. Extract text + captions from PDF
      2. Classify captions to tooth images
      3. Extract metadata for each tooth caption
      4. Write to review queue

    Returns all ReviewRows produced (including excluded ones).
    """
    pdf_path = Path(pdf_path)
    log.info("Processing %s", pdf_path.name)

    doc = fitz.open(pdf_path)
    full_text = "\n".join(page.get_text() for page in doc)

    if not full_text.strip():
        raise ValueError(
            f"{pdf_path.name} yielded no extractable text. "
            "It may be a scanned PDF — run OCR first (e.g. ocrmypdf)."
        )

    captions = find_captions(doc)
    log.info("Found %d figure captions", len(captions))

    if not captions:
        log.warning("No figure captions detected in %s", pdf_path.name)
        return []

    tooth_captions = classify_captions(captions, client)
    if not tooth_captions:
        log.warning("No tooth figure captions identified in %s", pdf_path.name)
        return []

    rows: list[ReviewRow] = []
    for cap in tooth_captions:
        first_id = queue.next_id() + len(rows)
        new_rows = extract_from_caption(
            caption=cap["text"],
            paper_text=full_text,
            first_tooth_id=first_id,
            source_pdf=str(pdf_path),
            client=client,
        )
        rows.extend(new_rows)

    queue.append_many(rows)
    n_excl = sum(1 for r in rows if r.meta_excluded)
    log.info(
        "Done: %d rows queued (%d included, %d excluded)",
        len(rows),
        len(rows) - n_excl,
        n_excl,
    )
    return rows


# CLI entry point

if __name__ == "__main__":
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Extract tooth metadata from a paper PDF."
    )
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument(
        "--dry-run", action="store_true", help="Estimate tokens, no API calls"
    )
    parser.add_argument(
        "--queue", default=os.getenv("REVIEW_QUEUE_PATH", "review_queue.csv")
    )
    parser.add_argument(
        "--rpm", type=float, default=10.0, help="Max requests per minute"
    )
    args = parser.parse_args()

    client = GeminiClient(dry_run=args.dry_run, rpm_limit=args.rpm)
    queue = ReviewQueue(args.queue)
    process_paper(args.pdf, client, queue)
