"""Writes the Tier 0 and Tier 1 results as Markdown and HTML reports stamped with the
pipeline fingerprint.

Produces:
  validate_report.md   — human-readable Markdown
  validate_report.html, same content as styled HTML (self-contained)

Both embed the pipeline fingerprint so results are tied to a frozen code state.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, UTC
from pathlib import Path

from validate.tier0 import FreezeResult
from validate.tier1 import Tier1Result
from validate.tier2 import Tier2Result


# Markdown helpers


def _pct(n: int, d: int) -> str:
    if d == 0:
        return "N/A"
    return f"{100 * n / d:.1f}%"


def _pass_fail(ok: bool) -> str:
    return "PASS" if ok else "**FAIL**"


def _row(cells: list) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(headers: list[str], rows: list[list]) -> str:
    sep = ["-" * max(len(h), 3) for h in headers]
    lines = [_row(headers), _row(sep)]
    lines += [_row(r) for r in rows]
    return "\n".join(lines)


# Section builders


def _section_tier0(freeze: FreezeResult) -> str:
    lines = [
        "## Tier 0 — Pipeline Freeze\n",
        "| Field | Value |",
        "|-------|-------|",
        f"| Fingerprint (short) | `{freeze.fingerprint}` |",
        f"| Fingerprint (SHA-256) | `{freeze.fingerprint_full}` |",
        f"| Source root | `{freeze.src_root}` |",
        f"| Files hashed | {freeze.n_files} |",
        "",
        "<details><summary>Per-file hashes</summary>",
        "",
        "```",
    ]
    for rel, h in sorted(freeze.file_hashes.items()):
        lines.append(f"{h[:12]}  {rel}")
    lines += ["```", "</details>", ""]
    return "\n".join(lines)


def _section_coverage(t1: Tier1Result) -> str:
    c = t1.coverage
    non_excl = c.total - c.excluded
    lines = [
        "## Tier 1A — Coverage\n",
        _table(
            ["Metric", "Count", "% of total"],
            [
                ["Total rows", c.total, "100%"],
                ["Excluded", c.excluded, _pct(c.excluded, c.total)],
                [
                    "Needs manual crop",
                    c.needs_manual_crop,
                    _pct(c.needs_manual_crop, non_excl),
                ],
                ["Good crop (file on disk)", c.good_crop, _pct(c.good_crop, non_excl)],
                [
                    "**Missing crop (FAIL)**" if c.missing_crop else "Missing crop",
                    c.missing_crop,
                    _pct(c.missing_crop, non_excl),
                ],
            ],
        ),
        "",
    ]
    if c.missing_crop:
        lines.append(
            f"**{c.missing_crop} teeth are non-excluded, non-manual but have no crop file on disk.**\n"
        )
        lines.append("Tooth_IDs: " + ", ".join(c.flagged_ids[:50]))
        if len(c.flagged_ids) > 50:
            lines.append(f" … and {len(c.flagged_ids) - 50} more")
        lines.append("")
    else:
        lines.append("All non-excluded, non-manual teeth have a crop file.  \n")
    return "\n".join(lines)


def _section_dedup(t1: Tier1Result) -> str:
    d = t1.dedup
    lines = [
        "## Tier 1B — Uniqueness / Deduplication\n",
        _table(
            ["Check", "Collisions", "Status"],
            [
                [
                    "Exact SHA-256 duplicates",
                    d.n_exact_collisions,
                    _pass_fail(d.n_exact_collisions == 0),
                ],
                [
                    "Near-duplicate (dhash ≤ 8)",
                    d.n_near_collisions,
                    _pass_fail(d.n_near_collisions == 0),
                ],
            ],
        ),
        "",
    ]
    if d.exact_groups:
        lines.append("**Exact-duplicate groups:**\n")
        for g in d.exact_groups[:10]:
            lines.append(f"- {', '.join(g)}")
        if len(d.exact_groups) > 10:
            lines.append(f"- … {len(d.exact_groups) - 10} more groups")
        lines.append("")
    if d.near_groups:
        lines.append("**Near-duplicate groups (dhash ≤ 8):**\n")
        for g in d.near_groups[:10]:
            lines.append(f"- {', '.join(g)}")
        if len(d.near_groups) > 10:
            lines.append(f"- … {len(d.near_groups) - 10} more groups")
        lines.append("")
    return "\n".join(lines)


def _section_plausibility(t1: Tier1Result) -> str:
    p = t1.plausibility
    lines = [
        "## Tier 1C — Plausibility\n",
        _table(
            ["Check", "Count", "Status"],
            [
                [
                    "Missing PBDB occurrence",
                    p.n_missing_occurrence,
                    "warning" if p.n_missing_occurrence else "OK",
                ],
                [
                    "Position word in View field (hard fail)",
                    p.n_invalid_view,
                    _pass_fail(p.n_invalid_view == 0),
                ],
                [
                    "Ambiguous view (anterior/posterior — needs triage)",
                    p.n_ambiguous_view,
                    "review" if p.n_ambiguous_view else "OK",
                ],
                [
                    "Low crop confidence (< 0.01)",
                    p.n_bbox_suspect,
                    "warning" if p.n_bbox_suspect else "OK",
                ],
            ],
        ),
        "",
    ]
    if p.flagged:
        # Separate hard-fail vs review rows for clarity
        hard_fail_items = [
            i
            for i in p.flagged
            if any(
                "position_in_view_field" in f or "invalid_view" in f for f in i["flags"]
            )
        ]
        review_items = [
            i
            for i in p.flagged
            if any("review_required:view_ambiguous" in f for f in i["flags"])
        ]

        # Print a combined list capped at 20; follow with the view-specific triage
        lines.append(f"**{len(p.flagged)} teeth flagged:**\n")
        shown = 0
        for item in p.flagged:
            if shown >= 20:
                break
            lines.append(f"- Tooth_ID {item['Tooth_ID']}: {', '.join(item['flags'])}")
            shown += 1
        if len(p.flagged) > 20:
            lines.append(f"- … {len(p.flagged) - 20} more")
        lines.append("")

        if hard_fail_items:
            lines.append(
                f"**Position-in-View-field (hard fail) — {len(hard_fail_items)} rows:**\n"
            )
            for item in hard_fail_items:
                lines.append(
                    f"- Tooth_ID {item['Tooth_ID']}: {', '.join(item['flags'])}"
                )
            lines.append("")

        if review_items:
            lines.append(
                f"**Ambiguous-view triage — {len(review_items)} rows "
                f"(anterior/posterior valid per protocol; confirm whether View or "
                f"Position leaked into wrong field):**\n"
            )
            for item in review_items:
                lines.append(
                    f"- Tooth_ID {item['Tooth_ID']}: {', '.join(item['flags'])}"
                )
            lines.append("")

    return "\n".join(lines)


def _section_efd_gate(t1: Tier1Result) -> str:
    g = t1.efd_gate
    if g.skipped:
        return (
            "## Tier 1D — EFD Reconstruction Gate\n\n_Skipped (`--skip-efd` flag)._\n"
        )
    if g.n_checked == 0:
        return (
            "## Tier 1D — EFD Reconstruction Gate\n\n"
            "Warning: no good-crop rows found to check. Verify that crop files exist on disk "
            "and that `meta_crop_needs_manual` / `meta_excluded` flags are set correctly.\n"
        )

    pass_rate = _pct(g.n_pass, g.n_checked)
    det_vals = [v for v in g.det_h1_values if not math.isnan(v)]
    det_min = f"{min(det_vals):.4f}" if det_vals else "N/A"
    det_max = f"{max(det_vals):.4f}" if det_vals else "N/A"
    det_neg = sum(1 for v in det_vals if v < 0)

    lines = [
        "## Tier 1D — EFD Reconstruction Gate\n",
        _table(
            ["Check", "Count", "Rate"],
            [
                ["Checked (good-crop rows)", g.n_checked, ""],
                ["PASS", g.n_pass, pass_rate],
                ["FAIL", g.n_fail, _pct(g.n_fail, g.n_checked)],
            ],
        ),
        "",
        f"**det(h1) range:** [{det_min}, {det_max}] | negative: {det_neg}",
        "",
    ]

    if g.failure_breakdown:
        lines.append("**Failure breakdown:**\n")
        breakdown_rows = sorted(g.failure_breakdown.items(), key=lambda x: -x[1])
        lines.append(_table(["Reason", "Count"], [[r, n] for r, n in breakdown_rows]))
        lines.append("")

    if g.flagged:
        lines.append(f"**First {min(20, len(g.flagged))} flagged teeth:**\n")
        lines.append(
            _table(
                ["Tooth_ID", "Reason", "IoU", "Hausdorff/R", "det(h1)"],
                [
                    [
                        f.tooth_id,
                        f.failure_reason[:50],
                        f"{f.roundtrip_iou:.3f}",
                        f"{f.hausdorff_frac:.3f}",
                        f"{f.det_h1:.4f}",
                    ]
                    for f in g.flagged[:20]
                ],
            )
        )
        if len(g.flagged) > 20:
            lines.append(
                f"\n… {len(g.flagged) - 20} more flagged teeth (see JSON for full list)"
            )
        lines.append("")

    return "\n".join(lines)


def _section_nef_parity(t1: Tier1Result) -> str:
    if not t1.nef_parity:
        return ""
    lines = ["## Tier 1E — NEF Parity (Pipeline EFD vs SHAPE)\n"]

    # Logic self-test
    st = t1.nef_selftest
    if st:
        passed = st.get("pass")
        if passed is None:
            lines.append(
                f"**NEF logic self-test:** SKIPPED — {st.get('reason', '?')}\n"
            )
        elif passed:
            lines.append(
                f"**NEF logic self-test: PASS** — EFD is deterministic; mapping "
                f"algorithm CAN identify a BMP when present.  "
                f"Self-distance = {st.get('self_distance', '?'):.4f} "
                f"(threshold {st.get('threshold', '?')}); "
                f"cross-distance = {st.get('cross_distance', 'N/A')!r} "
                f"(discriminable: {st.get('cross_discriminable', '?')}).  "
                f"Any 'unknown mapping' below is a **data gap**, not a logic bug.\n"
            )
        else:
            lines.append(
                f"**NEF logic self-test: FAIL** — self-distance "
                f"{st.get('self_distance', '?'):.4f} ≥ threshold "
                f"{st.get('threshold', '?')}. EFD may be non-deterministic; "
                f"investigate before trusting NEF parity results.\n"
            )
        lines.append("")
    for pr in t1.nef_parity:
        nef_name = Path(pr.nef_path).name
        lines.append(f"### {nef_name}\n")
        lines.append(
            _table(
                ["Metric", "Value"],
                [
                    ["Samples in NEF", pr.n_samples],
                    ["BMP mapping method", pr.mapping_method],
                    ["PASS", pr.n_pass],
                    ["FAIL", pr.n_fail],
                    ["Skipped / no BMP", pr.n_skip],
                ],
            )
        )
        lines.append("")
        if pr.n_fail:
            lines.append("**Failed samples:**\n")
            for d in pr.details:
                if d.get("status") == "FAIL":
                    lines.append(
                        f"- sample {d['sample']} (BMP {d.get('bmp_id', '?')}): "
                        f"max diff = {d.get('max_diff', '?'):.2e}"
                    )
            lines.append("")
        if pr.mapping_method == "unknown":
            lines.append(
                "**Warning: BMP-to-NEF mapping could not be established** "
                "(min Procrustes distance across all candidate BMPs exceeded 0.10 "
                "for at least one sample). The NEF file likely came from BMP files "
                "not present in the current BMP directory. "
                "This is a data-availability limitation, not a pipeline failure.\n"
            )
    return "\n".join(lines)


# Tier 2 sections


def _section_tier2(t2: Tier2Result) -> str:
    if t2.skipped_reason:
        return f"## Tier 2 — Gold-Standard Comparison\n\nSkipped: {t2.skipped_reason}\n"

    al = t2.alignment
    if al is None:
        return "## Tier 2 — Gold-Standard Comparison\n\n_No alignment result._\n"

    lines = ["## Tier 2 — Gold-Standard Comparison\n"]

    # Detection metrics
    mc = al.method_counts()
    n_conf = mc.get("confirmed", 0)
    n_spec_exact = mc.get("specimen-exact", 0)
    n_spec_fuzzy = mc.get("specimen-fuzzy", 0)
    n_fallback = mc.get("fallback", 0)
    n_reliable = n_conf + n_spec_exact
    headline_note = (
        "  \n_Headline recall/precision counts **reliable pairs only** "
        f"(confirmed + specimen-exact = {n_reliable}). Fuzzy ({n_spec_fuzzy}) and "
        f"fallback ({n_fallback}) pairs are shown but excluded from the numerator; "
        f"on serial catalogue numbers the fuzzy rule matches different teeth._"
    )
    lines += [
        "### 2A — Detection Metrics\n",
        _table(
            ["Metric", "Value"],
            [
                ["Human ground-truth rows", len(t2.human_rows)],
                ["Pipeline rows (test papers)", len(t2.pipeline_rows)],
                ["Matched (total)", len(al.matched)],
                ["  ↳ confirmed (human-verified)", n_conf],
                ["  ↳ specimen-exact (algorithm)", n_spec_exact],
                ["  ↳ specimen-fuzzy (algorithm, ≥90% ratio)", n_spec_fuzzy],
                ["  ↳ fallback (Species+Jaw+Side+Figure)", n_fallback],
                ["Missed (human-only, pipeline recall failure)", len(al.human_only)],
                ["Spurious (pipeline-only)", len(al.pipeline_only)],
                ["Recall", f"{t2.recall:.1%}" if t2.recall == t2.recall else "N/A"],
                [
                    "Precision",
                    f"{t2.precision:.1%}" if t2.precision == t2.precision else "N/A",
                ],
            ],
        ),
        headline_note,
        "",
    ]

    # Per-paper breakdown (extended with method columns)
    if al.paper_stats:
        lines.append("**Per-paper breakdown:**\n")
        if al.has_confirmed_mapping:
            lines.append(
                _table(
                    [
                        "Paper",
                        "Human",
                        "Pipeline",
                        "Matched",
                        "Confirmed",
                        "Spec-exact",
                        "Spec-fuzzy",
                        "Fallback",
                        "Missed",
                        "Spurious",
                    ],
                    [
                        [
                            paper,
                            ps["human"],
                            ps["pipeline"],
                            ps["matched"],
                            ps.get("confirmed", 0),
                            ps.get("specimen_exact", 0),
                            ps.get("specimen_fuzzy", 0),
                            ps.get("fallback", 0),
                            ps["missed"],
                            ps["spurious"],
                        ]
                        for paper, ps in sorted(al.paper_stats.items())
                    ],
                )
            )
        else:
            lines.append(
                _table(
                    [
                        "Paper",
                        "Human",
                        "Pipeline",
                        "Matched",
                        "Spec-exact",
                        "Spec-fuzzy",
                        "Fallback",
                        "Missed",
                        "Spurious",
                    ],
                    [
                        [
                            paper,
                            ps["human"],
                            ps["pipeline"],
                            ps["matched"],
                            ps.get("specimen_exact", 0),
                            ps.get("specimen_fuzzy", 0),
                            ps.get("fallback", 0),
                            ps["missed"],
                            ps["spurious"],
                        ]
                        for paper, ps in sorted(al.paper_stats.items())
                    ],
                )
            )
        lines.append("")

    # Fallback-pair warning when no confirmed mapping is present
    if not al.has_confirmed_mapping and n_fallback > 0:
        lines.append(
            f"> **Note:** {n_fallback} pair(s) matched via the fallback key "
            f"(Species+Jaw+Side+Figure) rather than by specimen ID. These matches "
            f"are less reliable. Provide `--confirmed-mapping` to anchor stats on "
            f"human-verified pairs.\n"
        )

    # Missed rows
    if al.human_only:
        lines.append(
            f"**Missed (not detected by pipeline) — {len(al.human_only)} rows:**\n"
        )
        lines.append(
            _table(
                ["Tooth_ID", "Species", "Specimen", "Figure", "Reference"],
                [
                    [
                        r.get("Tooth_ID", ""),
                        r.get("Species", ""),
                        r.get("Specimen", ""),
                        r.get("Figure", ""),
                        r.get("Reference", ""),
                    ]
                    for r in al.human_only[:20]
                ],
            )
        )
        if len(al.human_only) > 20:
            lines.append(f"\n… {len(al.human_only) - 20} more")
        lines.append("")

    # Metadata agreement
    if t2.metadata_agreement:
        n_basis = len(al.pairs_by_method("confirmed", "specimen-exact"))
        basis_note = (
            f"_Agreement computed on {n_basis} reliable pairs "
            f"(confirmed + specimen-exact). Fuzzy/fallback pairs excluded._\n"
        )
        lines += ["### 2B — Metadata Field Agreement\n", basis_note]
        ag_rows = []
        for fname, ag in t2.metadata_agreement.items():
            if ag.n_compared == 0:
                continue
            rate_str = f"{ag.rate():.1%}"
            status = (
                "OK"
                if ag.rate() >= 0.90
                else ("review" if ag.rate() >= 0.70 else "**FAIL**")
            )
            ag_rows.append([fname, ag.n_agree, ag.n_compared, rate_str, status])
        lines.append(_table(["Field", "Agree", "Compared", "Rate", "Status"], ag_rows))
        lines.append("")

        # Disagreements detail (top 5 fields with most failures)
        failing = [
            (f, ag)
            for f, ag in t2.metadata_agreement.items()
            if ag.n_compared > 0 and ag.disagreements
        ]
        failing.sort(key=lambda x: -(x[1].n_compared - x[1].n_agree))
        for fname, ag in failing[:3]:
            lines.append(
                f"<details><summary>{fname} disagreements "
                f"({len(ag.disagreements)} shown)</summary>\n"
            )
            lines.append(
                _table(
                    ["Human Tooth", "Pipeline Tooth", "Human value", "Pipeline value"],
                    [
                        [
                            d["human_tooth"],
                            d["pipeline_tooth"],
                            d["human"],
                            d["pipeline"],
                        ]
                        for d in ag.disagreements[:15]
                    ],
                )
            )
            lines.append("\n</details>\n")

    # Shape statistics
    ss = t2.shape_stats
    if ss is not None:
        lines += ["### 2C — Shape Comparison (Procrustes)\n"]
        if ss.n_compared == 0:
            lines.append(
                "No shape pairs could be loaded (check BMP/crop availability).\n"
            )
        else:
            lines.append(
                _table(
                    ["Metric", "Value"],
                    [
                        ["Pairs attempted", ss.n_pairs],
                        ["Pairs compared", ss.n_compared],
                        ["Load failures", ss.n_load_fail],
                        [
                            "Procrustes distance — median",
                            f"{ss.procrustes_median:.4f}"
                            if ss.procrustes_median == ss.procrustes_median
                            else "N/A",
                        ],
                        [
                            "Procrustes distance — IQR",
                            f"{ss.procrustes_iqr:.4f}"
                            if ss.procrustes_iqr == ss.procrustes_iqr
                            else "N/A",
                        ],
                        [
                            "Procrustes distance — P90",
                            f"{ss.procrustes_p90:.4f}"
                            if ss.procrustes_p90 == ss.procrustes_p90
                            else "N/A",
                        ],
                        [
                            "ICC(2,1) on EFD PC scores",
                            f"{ss.icc_value:.3f} 95%CI=[{ss.icc_ci_low:.3f},{ss.icc_ci_high:.3f}]"
                            if ss.icc_n_pairs > 0
                            else "N/A (too few pairs)",
                        ],
                        [
                            "PCA Bhattacharyya overlap",
                            f"{ss.pca_overlap_score:.3f}"
                            if ss.pca_overlap_score == ss.pca_overlap_score
                            else "N/A",
                        ],
                    ],
                )
            )
            lines.append("")

            # Per-pair table (worst 10)
            bad = sorted(
                [pr for pr in ss.pair_results if pr.load_ok],
                key=lambda x: -x.procrustes_dist,
            )[:10]
            if bad:
                lines.append("**Worst 10 Procrustes pairs:**\n")
                lines.append(
                    _table(
                        ["Human ID", "Pipeline ID", "Paper", "Procrustes"],
                        [
                            [
                                pr.human_tooth_id,
                                pr.pipeline_tooth_id,
                                pr.paper,
                                f"{pr.procrustes_dist:.4f}",
                            ]
                            for pr in bad
                        ],
                    )
                )
                lines.append("")

            if ss.overlay_paths:
                lines.append(
                    f"Shape overlay images: {len(ss.overlay_paths)} saved to "
                    f"`{Path(ss.overlay_paths[0]).parent}`\n"
                )

    return "\n".join(lines)


def _section_seeded_tests(t1: Tier1Result) -> str:
    if not t1.seeded_tests:
        return ""
    lines = ["## Seeded Regression Tests\n"]
    rows = [
        [name.replace("_", " "), _pass_fail(ok)] for name, ok in t1.seeded_tests.items()
    ]
    lines.append(_table(["Test", "Result"], rows))
    lines.append("")
    return "\n".join(lines)


# Main report functions


def build_markdown(
    freeze: FreezeResult,
    t1: Tier1Result,
    t2: Tier2Result | None = None,
    generated_at: str | None = None,
) -> str:
    if generated_at is None:
        generated_at = datetime.now(UTC).isoformat(timespec="seconds")

    sections = [
        "# Shark Teeth Digitization — Validation Report\n",
        f"Generated: {generated_at}  \nPipeline fingerprint: `{freeze.fingerprint}`\n",
        "---\n",
        _section_tier0(freeze),
        _section_coverage(t1),
        _section_dedup(t1),
        _section_plausibility(t1),
        _section_efd_gate(t1),
        _section_nef_parity(t1),
        _section_seeded_tests(t1),
    ]
    if t2 is not None:
        sections.append(_section_tier2(t2))
    return "\n".join(sections)


def build_html(md: str) -> str:
    """Wrap Markdown content in a minimal self-contained HTML page."""
    # Escape for embedding; use a simple pre-formatted fallback
    escaped = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Shark Teeth Validation Report</title>
<style>
  body {{ font-family: -apple-system, sans-serif; max-width: 960px; margin: 2em auto; padding: 0 1em; line-height: 1.5; }}
  pre {{ background: #f4f4f4; padding: 1em; overflow-x: auto; }}
  code {{ background: #f0f0f0; padding: 0.1em 0.3em; border-radius: 3px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1em 0; }}
  th, td {{ border: 1px solid #ccc; padding: 0.4em 0.8em; text-align: left; }}
  th {{ background: #f0f4f8; }}
  h1, h2, h3 {{ border-bottom: 1px solid #e0e0e0; padding-bottom: 0.2em; }}
  details summary {{ cursor: pointer; color: #0070c9; }}
</style>
</head>
<body>
<pre style="white-space:pre-wrap;font-family:inherit;">{escaped}</pre>
</body>
</html>"""


def write_reports(
    freeze: FreezeResult,
    t1: Tier1Result,
    t2: Tier2Result | None = None,
    out_dir: Path = Path("validate_output"),
    also_json: bool = True,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    md = build_markdown(freeze, t1, t2, now)
    html = build_html(md)

    paths: dict[str, Path] = {}
    md_path = out_dir / "validate_report.md"
    html_path = out_dir / "validate_report.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(html, encoding="utf-8")
    paths["markdown"] = md_path
    paths["html"] = html_path

    if also_json:
        # Serialize tier1 summary (non-image data) for downstream use
        summary = {
            "generated_at": now,
            "fingerprint": freeze.fingerprint,
            "fingerprint_full": freeze.fingerprint_full,
            "coverage": {
                "total": t1.coverage.total,
                "excluded": t1.coverage.excluded,
                "needs_manual": t1.coverage.needs_manual_crop,
                "good_crop": t1.coverage.good_crop,
                "missing_crop": t1.coverage.missing_crop,
                "missing_ids": t1.coverage.flagged_ids,
            },
            "dedup": {
                "n_exact_collisions": t1.dedup.n_exact_collisions,
                "n_near_collisions": t1.dedup.n_near_collisions,
                "exact_groups": t1.dedup.exact_groups[:100],
                "near_groups": t1.dedup.near_groups[:100],
            },
            "plausibility": {
                "n_missing_occurrence": t1.plausibility.n_missing_occurrence,
                "n_invalid_view": t1.plausibility.n_invalid_view,
                "n_bbox_suspect": t1.plausibility.n_bbox_suspect,
                "flagged": t1.plausibility.flagged[:200],
            },
            "efd_gate": {
                "n_checked": t1.efd_gate.n_checked,
                "n_pass": t1.efd_gate.n_pass,
                "n_fail": t1.efd_gate.n_fail,
                "failure_breakdown": t1.efd_gate.failure_breakdown,
                "det_h1_min": min(t1.efd_gate.det_h1_values, default=None),
                "det_h1_max": max(t1.efd_gate.det_h1_values, default=None),
                "flagged": [
                    {
                        "tooth_id": f.tooth_id,
                        "reason": f.failure_reason,
                        "iou": f.roundtrip_iou,
                        "hausdorff_frac": f.hausdorff_frac,
                        "det_h1": f.det_h1,
                        "notes": f.notes,
                    }
                    for f in t1.efd_gate.flagged
                ],
            },
            "nef_parity": [
                {
                    "nef": p.nef_path,
                    "n_samples": p.n_samples,
                    "mapping_method": p.mapping_method,
                    "n_pass": p.n_pass,
                    "n_fail": p.n_fail,
                    "n_skip": p.n_skip,
                    "details": p.details,
                }
                for p in t1.nef_parity
            ],
            "seeded_tests": t1.seeded_tests,
        }
        if t2 is not None:
            al = t2.alignment
            ss = t2.shape_stats
            summary["tier2"] = {
                "skipped_reason": t2.skipped_reason,
                "n_human_rows": len(t2.human_rows),
                "n_pipeline_rows": len(t2.pipeline_rows),
                "n_matched": len(al.matched) if al else 0,
                "n_missed": len(al.human_only) if al else 0,
                "n_spurious": len(al.pipeline_only) if al else 0,
                "recall": t2.recall,
                "precision": t2.precision,
                "metadata_agreement": {
                    f: {
                        "rate": ag.rate(),
                        "n_compared": ag.n_compared,
                        "n_agree": ag.n_agree,
                    }
                    for f, ag in t2.metadata_agreement.items()
                }
                if t2.metadata_agreement
                else {},
                "shape": {
                    "n_compared": ss.n_compared,
                    "procrustes_median": ss.procrustes_median,
                    "procrustes_iqr": ss.procrustes_iqr,
                    "procrustes_p90": ss.procrustes_p90,
                    "icc": ss.icc_value,
                    "icc_ci": [ss.icc_ci_low, ss.icc_ci_high],
                    "pca_overlap": ss.pca_overlap_score,
                }
                if ss is not None
                else None,
            }
        json_path = out_dir / "validate_summary.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        paths["json"] = json_path

    return paths
