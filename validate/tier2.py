"""Tier 2 comparison of pipeline rows against the gold-standard ground truth for the
test papers.

Steps:
  A. Load ground-truth rows from test_materials/ground_truth.tsv
  B. Load pipeline rows for the test papers from queue.db
  C. Align human ↔ pipeline rows
  D. Detection metrics (recall / precision)
  E. Metadata field agreement
  F. Shape comparison (Procrustes, ICC, PCA)
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from shark_teeth.queue_db import QueueDB

from validate.alignment import (
    AlignmentResult,
    FieldAgreement,
    align,
    canonical_paper,
    compute_metadata_agreement,
    load_confirmed_mapping,
)
from validate.shape_stats import ShapeStats, compute_shape_stats


# Test papers (canonical form)

TEST_PAPERS_CANONICAL = {
    canonical_paper("Halter, 1995"),
    canonical_paper("Thies, 1981"),
    canonical_paper("Vullo, 2005"),
    canonical_paper("Vullo et al., 2007"),
    canonical_paper("Sokolskyi and Guinot, 2021"),
    canonical_paper("Sokolskyi & Guinot, 2021"),
    canonical_paper("Villafaña et al., 2025"),
}


# Result dataclass


@dataclass
class Tier2Result:
    human_rows: list[dict] = field(default_factory=list)
    pipeline_rows: list[dict] = field(default_factory=list)
    alignment: AlignmentResult | None = None
    metadata_agreement: dict[str, FieldAgreement] = field(default_factory=dict)
    shape_stats: ShapeStats | None = None
    skipped_reason: str = ""  # non-empty if Tier 2 was skipped

    @property
    def recall(self) -> float:
        return self.alignment.recall() if self.alignment else float("nan")

    @property
    def precision(self) -> float:
        return self.alignment.precision() if self.alignment else float("nan")


# Loaders


def load_ground_truth(tsv_path: Path) -> list[dict]:
    """Parse ground_truth.tsv into a list of dicts."""
    if not tsv_path.exists():
        return []
    rows = []
    with tsv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append(dict(row))
    return rows


def load_pipeline_rows_for_test_papers(
    db_path: Path,
    target_canonicals: set[str] | None = None,
) -> list[dict]:
    """Load all non-excluded pipeline rows whose source PDF is a test paper."""
    if not db_path.exists():
        return []
    if target_canonicals is None:
        target_canonicals = TEST_PAPERS_CANONICAL

    db = QueueDB(db_path)
    # read_all() returns list[dict] with all values as strings
    all_rows = db.read_all()
    out = []
    _truthy_vals = {"1", "true", "yes"}
    for r in all_rows:
        if str(r.get("meta_excluded", "")).strip().lower() in _truthy_vals:
            continue
        src = r.get("meta_source_pdf", "") or ""
        if canonical_paper(src) in target_canonicals:
            out.append(r)
    return out


# Main runner


def run_tier2(
    db_path: Path,
    gt_path: Path,
    bmp_dir: Path,
    extra_bmp_dirs: list[Path] | None = None,
    overlay_dir: Path | None = None,
    skip_shape: bool = False,
    verbose: bool = False,
    confirmed_mapping_path: Path | None = None,
) -> Tier2Result:
    """
    Run the full Tier 2 pipeline.

    Parameters
    ----------
    db_path      : path to queue.db
    gt_path      : path to test_materials/ground_truth.tsv
    bmp_dir      : path to human BMP directory
    overlay_dir  : if set, write side-by-side shape overlay images here
    skip_shape   : if True, skip the Procrustes / ICC / PCA computation
    verbose      : print progress
    """
    result = Tier2Result()

    # A. Load ground truth
    result.human_rows = load_ground_truth(gt_path)
    if not result.human_rows:
        result.skipped_reason = f"ground_truth.tsv not found or empty at {gt_path}"
        return result
    if verbose:
        print(f"  Ground truth: {len(result.human_rows)} rows from {gt_path}")

    # B. Load pipeline rows
    result.pipeline_rows = load_pipeline_rows_for_test_papers(db_path)
    if not result.pipeline_rows:
        result.skipped_reason = (
            "No pipeline rows found for test papers in queue.db. "
            "Run pdf_ingestion on the test PDFs first."
        )
        return result
    if verbose:
        print(f"  Pipeline rows for test papers: {len(result.pipeline_rows)}")

    # C. Alignment
    if verbose:
        print("  Aligning human rows to pipeline rows …")
    confirmed_mapping = None
    if confirmed_mapping_path is not None:
        confirmed_mapping = load_confirmed_mapping(confirmed_mapping_path)
        if verbose:
            print(
                f"    Confirmed mapping: {len(confirmed_mapping)} pairs from "
                f"{confirmed_mapping_path}"
            )
    result.alignment = align(
        result.human_rows,
        result.pipeline_rows,
        confirmed_mapping=confirmed_mapping,
    )
    al = result.alignment
    n_match = len(al.matched)
    n_miss = len(al.human_only)
    n_spur = len(al.pipeline_only)
    if verbose:
        print(
            f"    Matched: {n_match}  |  Missed (human-only): {n_miss}  |  "
            f"Spurious (pipeline-only): {n_spur}"
        )
        mc = al.method_counts()
        if mc:
            print(
                "    Match methods: "
                + "  ".join(f"{k}={v}" for k, v in sorted(mc.items()))
            )
        print(f"    Recall: {al.recall():.2%}  |  Precision: {al.precision():.2%}")
        for paper, ps in al.paper_stats.items():
            print(
                f"      {paper}: H={ps['human']} P={ps['pipeline']} "
                f"M={ps['matched']} miss={ps['missed']} spur={ps['spurious']}"
            )

    # D+E. Metadata agreement
    if result.alignment.matched:
        if verbose:
            print("  Computing metadata field agreement …")
        # Always restrict agreement to RELIABLE pairs (confirmed + specimen-exact)
        # so fuzzy matches, which pair genuinely different teeth on serial
        # catalogue numbers, never pollute the field-agreement stats.
        methods_filter = {"confirmed", "specimen-exact"}
        result.metadata_agreement = compute_metadata_agreement(
            result.alignment.matched, methods=methods_filter
        )
        if verbose:
            n_basis = len(al.pairs_by_method("confirmed", "specimen-exact"))
            print(
                f"    Agreement basis: {n_basis} reliable pairs "
                f"(confirmed + specimen-exact)"
            )
            for f, ag in result.metadata_agreement.items():
                if ag.n_compared > 0:
                    print(
                        f"    {f:20s}: {ag.n_agree}/{ag.n_compared} ({ag.rate():.1%})"
                    )

    # F. Shape comparison
    # Only reliable pairs, Procrustes/ICC on fuzzy-mispaired teeth compares two
    # DIFFERENT teeth and produces meaningless agreement (the prior ICC≈0.05).
    _reliable_pairs = al.pairs_by_method("confirmed", "specimen-exact")
    if not skip_shape and _reliable_pairs:
        if verbose:
            print(
                "  Computing shape statistics (Procrustes / ICC / PCA) "
                f"on {len(_reliable_pairs)} reliable pairs …"
            )
        result.shape_stats = compute_shape_stats(
            matched=_reliable_pairs,
            bmp_dir=bmp_dir,
            bmp_dirs=extra_bmp_dirs,
            overlay_dir=overlay_dir,
        )
        if verbose:
            ss = result.shape_stats
            print(
                f"    Compared: {ss.n_compared}/{ss.n_pairs}  "
                f"load failures: {ss.n_load_fail}"
            )
            if ss.n_compared > 0:
                print(
                    f"    Procrustes median={ss.procrustes_median:.3f}  "
                    f"IQR={ss.procrustes_iqr:.3f}  P90={ss.procrustes_p90:.3f}"
                )
                if ss.icc_n_pairs > 0:
                    print(
                        f"    ICC(2,1)={ss.icc_value:.3f}  "
                        f"95%CI=[{ss.icc_ci_low:.3f},{ss.icc_ci_high:.3f}]  "
                        f"n={ss.icc_n_pairs}"
                    )
                if not (ss.pca_overlap_score != ss.pca_overlap_score):
                    print(f"    PCA Bhattacharyya overlap={ss.pca_overlap_score:.3f}")

    return result
