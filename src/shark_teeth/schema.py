"""Pydantic models and column order for tooth rows, review rows, extraction results and
confidence levels.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NEEDS_REVIEW = "needs_review"


# Fields where Gemini output must always be flagged for human review
ALWAYS_NEEDS_REVIEW = {"PBDB_occurrence", "Body_length"}

# Spreadsheet column order (used for CSV output)
TOOTH_ROW_COLUMNS = [
    "Tooth_ID",
    "Individual_ID",
    "Species",
    "Specimen",
    "PBDB_occurrence",
    "Number",
    "Position",
    "Jaw",
    "Side",
    "Sex",
    "Body_length",
    "Length_type",
    "View",
    "Mirrored",
    "Reference",
    "Figure",
    "Notes",
]


class ToothRow(BaseModel):
    """One row in the master Tooth data spreadsheet."""

    Tooth_ID: int
    Individual_ID: int | None = None
    Species: str | None = None
    Specimen: str | None = None
    PBDB_occurrence: int | None = None
    Number: str | None = None
    Position: str | None = None
    Jaw: Literal["upper", "lower"] | None = None
    Side: Literal["left", "right"] | None = None
    Sex: str | None = None
    Body_length: float | None = None
    Length_type: str | None = None
    View: Literal["labial", "lingual", "anterior", "posterior"] | None = None
    Mirrored: Literal["Yes", "No"] | None = None
    Reference: str | None = None
    Figure: str | None = None
    Notes: str | None = None


class ExtractionConfidence(BaseModel):
    """Per-field confidence returned by the extractor."""

    Species: str = Confidence.MEDIUM
    Individual_ID: str = Confidence.MEDIUM
    Specimen: str = Confidence.NEEDS_REVIEW
    PBDB_occurrence: str = Confidence.NEEDS_REVIEW
    Number: str = Confidence.MEDIUM
    Position: str = Confidence.MEDIUM
    Jaw: str = Confidence.MEDIUM
    Side: str = Confidence.MEDIUM
    Sex: str = Confidence.MEDIUM
    Body_length: str = Confidence.NEEDS_REVIEW
    Length_type: str = Confidence.MEDIUM
    View: str = Confidence.MEDIUM
    Mirrored: str = Confidence.MEDIUM
    Reference: str = Confidence.HIGH
    Figure: str = Confidence.HIGH
    Notes: str = Confidence.MEDIUM


class ExtractionResult(BaseModel):
    """Raw structured response parsed from Gemini output."""

    Species: str | None = None
    Individual_ID: int | None = None
    Specimen: str | None = None
    PBDB_occurrence: int | None = None
    Number: str | None = None
    Position: str | None = None
    Jaw: str | None = None
    Side: str | None = None
    Sex: str | None = None
    Body_length: float | None = None
    Length_type: str | None = None
    View: str | None = None
    Mirrored: str | None = None
    Reference: str | None = None
    Figure: str | None = None
    Notes: str | None = None
    confidence: ExtractionConfidence = Field(default_factory=ExtractionConfidence)

    # Gemini sometimes returns a multi-valued free-text field (e.g. View) as a JSON
    # array like ["labial", "lingual"] instead of a comma string. Coerce lists to a
    # comma-joined string so a single stray array does not fail-validate the whole
    # item (which would silently drop View and every other field to defaults).
    @field_validator(
        "Species",
        "Specimen",
        "Number",
        "Position",
        "Jaw",
        "Side",
        "Sex",
        "Length_type",
        "View",
        "Mirrored",
        "Reference",
        "Figure",
        "Notes",
        mode="before",
    )
    @classmethod
    def _coerce_list_to_str(cls, v):
        if isinstance(v, (list, tuple)):
            return ", ".join(str(x).strip() for x in v if str(x).strip())
        return v


class ClassificationResponse(BaseModel):
    """Gemini response for caption classification."""

    tooth_indices: list[int]


class ReviewRow(BaseModel):
    """A draft ToothRow plus extraction metadata, written to the review queue CSV."""

    # Spreadsheet columns
    Tooth_ID: int
    Individual_ID: int | None = None
    Species: str | None = None
    Specimen: str | None = None
    PBDB_occurrence: int | None = None
    Number: str | None = None
    Position: str | None = None
    Jaw: str | None = None
    Side: str | None = None
    Sex: str | None = None
    Body_length: float | None = None
    Length_type: str | None = None
    View: str | None = None
    Mirrored: str | None = None
    Reference: str | None = None
    Figure: str | None = None
    Notes: str | None = None

    # Extraction metadata
    meta_excluded: bool = False
    meta_exclusion_reason: str | None = None
    meta_source_pdf: str | None = None
    meta_caption_text: str | None = None
    meta_caption_index: int | None = None  # per-paper caption index this row came from.
    # Makes ingest progress derivable from the queue
    # itself (single source of truth) instead of the
    # separate vision-cache ingest_progress table.
    meta_caption_label: str | None = None  # The caption's figure identifier as written
    # ("Fig. 8", "Plate 2, fig 3", "Abb. 1"). Kept so
    # every row carries its figure NUMBER even when the
    # panel label is just a letter, the human fallback
    # for identifying/correcting a wrong-figure crop.
    meta_stable_key: str | None = None  # Re-ingest-stable identity:
    # "paper|specimen-or-panel|caption_index|figure".
    # Unlike Tooth_ID (a positional MAX+1 sequence that
    # shifts across re-ingests), this identifies the same
    # physical figured tooth run-to-run, key mappings and
    # cross-run joins on this, not Tooth_ID.

    # Approval & commit tracking
    meta_approved: bool = False
    meta_committed: bool = False
    meta_committed_at: str | None = None  # ISO-8601 timestamp set by committer
    meta_is_modern: bool = False  # True = modern shark; PBDB_occurrence must be blank
    meta_individual_key: str | None = None  # String grouping key; rows sharing this key
    # receive the same Individual_ID at commit time
    meta_pending_tooth_id: int | None = (
        None  # Set before sheet write; cleared after commit
    )

    # Image paths (set by pdf_ingestion)
    meta_figure_path: str | None = None  # extracted plate/figure image path
    meta_crop_path: str | None = None  # cleaned single-tooth crop path
    meta_overlay_path: str | None = None  # plate with bbox overlay path
    meta_bmp_path: str | None = None  # final oriented BMP path (set on approve)

    # Figure analysis (set by pdf_ingestion)
    meta_drawing_only: bool = False  # True if figure is a line drawing (no photo)
    meta_needs_supervisor: bool = False  # True if this tooth needs expert attention
    meta_supervisor_reason: str | None = None

    # Crop info (updatable via review tool)
    meta_crop_bbox: str | None = None  # "x,y,w,h" in original plate pixel coords
    meta_crop_confidence: str | None = None  # "high"/"medium"/"low"/"needs_manual_crop"
    meta_crop_needs_manual: bool = False

    # Orientation proposals (overridable via review tool)
    meta_proposed_rotation_deg: float | None = None
    meta_proposed_mirror: bool = False
    meta_orientation_confirmed: bool = False  # True once human has confirmed

    # Condition (set by pdf_ingestion)
    meta_condition: str | None = None  # "complete"/"worn"/"chipped"/"incomplete"
    meta_condition_needs_review: bool = False

    # Per-field confidence
    meta_conf_Species: str = Confidence.MEDIUM
    meta_conf_Individual_ID: str = Confidence.MEDIUM
    meta_conf_Specimen: str = Confidence.NEEDS_REVIEW
    meta_conf_PBDB_occurrence: str = Confidence.NEEDS_REVIEW
    meta_conf_Number: str = Confidence.MEDIUM
    meta_conf_Position: str = Confidence.MEDIUM
    meta_conf_Jaw: str = Confidence.MEDIUM
    meta_conf_Side: str = Confidence.MEDIUM
    meta_conf_Sex: str = Confidence.MEDIUM
    meta_conf_Body_length: str = Confidence.NEEDS_REVIEW
    meta_conf_Length_type: str = Confidence.MEDIUM
    meta_conf_View: str = Confidence.MEDIUM
    meta_conf_Mirrored: str = Confidence.MEDIUM
    meta_conf_Reference: str = Confidence.HIGH
    meta_conf_Figure: str = Confidence.HIGH
    meta_conf_Notes: str = Confidence.MEDIUM

    @classmethod
    def csv_fieldnames(cls) -> list[str]:
        return list(cls.model_fields.keys())

    def to_csv_dict(self) -> dict:
        return self.model_dump()

    def to_tooth_row(self) -> ToothRow:
        return ToothRow(**{k: getattr(self, k) for k in TOOTH_ROW_COLUMNS})
