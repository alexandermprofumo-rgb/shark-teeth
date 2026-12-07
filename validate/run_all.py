"""Runs the validation tiers and writes their reports.

Usage:
  python -m validate.run_all [options]

  --freeze          Compute and save the pipeline fingerprint (first run).
  --check-freeze    Abort if source has changed since last freeze.
  --skip-efd        Skip the EFD reconstruction gate (fast mode for CI).
  --max-efd N       Run EFD gate on at most N rows (default: all).
  --no-tests        Skip seeded regression tests.
  --skip-tier2      Skip Tier 2 gold-standard comparison.
  --skip-shape      Skip Procrustes/ICC/PCA computation in Tier 2.
  --out DIR         Output directory (default: validate_output/).
  --db PATH         Path to queue.db (default: queue.db).
  --nef PATH        Add a NEF file for parity check (repeatable).
  --nef-ids NEF:IDS Add candidate BMP IDs for a NEF (e.g. nef_16.nef:1071,1072,...).
  --bmp-dir PATH    Human BMP directory (default: test_materials/Images completed).
  --gt PATH         Ground truth TSV (default: test_materials/ground_truth.tsv).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from validate.tier0 import assert_unchanged, compute_freeze, save_freeze
from validate.tier1 import run_tier1
from validate.tier2 import run_tier2
from validate.report import write_reports

_FREEZE_PATH = Path("validate_output/pipeline.freeze.json")


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shark teeth validation toolkit")
    p.add_argument(
        "--freeze", action="store_true", help="Compute and save pipeline fingerprint"
    )
    p.add_argument(
        "--check-freeze",
        action="store_true",
        help="Abort if source differs from saved freeze",
    )
    p.add_argument(
        "--skip-efd", action="store_true", help="Skip EFD reconstruction gate"
    )
    p.add_argument(
        "--max-efd",
        type=int,
        default=None,
        metavar="N",
        help="Run EFD gate on at most N rows",
    )
    p.add_argument(
        "--no-tests", action="store_true", help="Skip seeded regression tests"
    )
    p.add_argument(
        "--out",
        default="validate_output",
        metavar="DIR",
        help="Output directory (default: validate_output)",
    )
    p.add_argument("--db", default="queue.db", metavar="PATH", help="queue.db path")
    p.add_argument(
        "--nef",
        action="append",
        default=[],
        metavar="PATH",
        help="NEF file for parity check (repeatable)",
    )
    p.add_argument(
        "--nef-ids",
        action="append",
        default=[],
        metavar="NEF:IDS",
        help="BMP candidate IDs for a NEF, comma-separated",
    )
    p.add_argument(
        "--bmp-dir",
        default="test_materials/Images completed",
        metavar="PATH",
        help="Primary human BMP directory",
    )
    p.add_argument(
        "--extra-bmp-dir",
        action="append",
        default=[],
        metavar="PATH",
        help="Extra BMP directories to search (repeatable)",
    )
    p.add_argument(
        "--skip-tier2", action="store_true", help="Skip Tier 2 gold-standard comparison"
    )
    p.add_argument(
        "--skip-shape", action="store_true", help="Skip Procrustes/ICC/PCA in Tier 2"
    )
    p.add_argument(
        "--gt",
        default="test_materials/ground_truth.tsv",
        metavar="PATH",
        help="Ground truth TSV path",
    )
    p.add_argument(
        "--confirmed-mapping",
        default=None,
        metavar="PATH",
        help="Human-confirmed human_id↔pipeline_id TSV (overrides algorithm "
        "for headline stats and agreement)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()

    # Tier 0: fingerprint
    print("=== Tier 0: Pipeline freeze ===")
    freeze = compute_freeze()
    print(f"  Fingerprint: {freeze.fingerprint} ({freeze.n_files} files)")

    if args.freeze:
        save_freeze(freeze, _FREEZE_PATH)
        print(f"  Saved freeze → {_FREEZE_PATH}")

    if args.check_freeze:
        if not _FREEZE_PATH.exists():
            print(f"ERROR: No freeze file at {_FREEZE_PATH}. Run with --freeze first.")
            return 1
        try:
            assert_unchanged(_FREEZE_PATH)
            print("  Source matches frozen state.")
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            return 1

    # NEF config
    nef_paths = [Path(p) for p in args.nef if Path(p).exists()]
    nef_candidate_ids: dict[str, list[int]] = {}
    for spec in args.nef_ids:
        nef_name, ids_str = spec.split(":", 1)
        ids = [int(x.strip()) for x in ids_str.split(",") if x.strip().isdigit()]
        nef_candidate_ids[nef_name] = ids

    # If no NEFs specified but defaults exist, use them
    if not nef_paths:
        default_nefs = [
            Path("test_materials/nef_16.nef"),
            Path("test_materials/nef_73.nef"),
        ]
        nef_paths = [p for p in default_nefs if p.exists()]
        if nef_paths:
            print(f"  Auto-detected NEF files: {[p.name for p in nef_paths]}")
            # nef_16.nef count=16 matches Halter 1995 BMP range 1071–1086
            nef_candidate_ids.setdefault("nef_16.nef", list(range(1071, 1087)))

    # Tier 1: corpus invariants
    print("\n=== Tier 1: Corpus invariants ===")
    t1 = run_tier1(
        db_path=Path(args.db),
        bmp_dir=Path(args.bmp_dir),
        nef_paths=nef_paths,
        nef_candidate_ids=nef_candidate_ids,
        skip_efd=args.skip_efd,
        max_efd_rows=args.max_efd,
        verbose=True,
        run_tests=not args.no_tests,
        tmp_dir=out_dir / "_seeded_tmp",
    )

    # Tier 2: gold-standard comparison
    t2 = None
    if not args.skip_tier2:
        print("\n=== Tier 2: Gold-standard comparison ===")
        overlay_dir = out_dir / "shape_overlays"
        extra_bmp = [Path(p) for p in args.extra_bmp_dir if Path(p).is_dir()]
        # Auto-detect Images to process alongside Images completed
        auto_extra = Path("test_materials/Images to process")
        if auto_extra.is_dir() and auto_extra not in extra_bmp:
            extra_bmp.append(auto_extra)
        confirmed_map_path = (
            Path(args.confirmed_mapping) if args.confirmed_mapping else None
        )
        if confirmed_map_path is not None:
            from validate.alignment import (
                ConfirmedMappingFormatError,
                load_confirmed_mapping,
            )

            try:
                load_confirmed_mapping(confirmed_map_path)  # validate early
            except ConfirmedMappingFormatError as exc:
                print(f"ERROR: {exc}")
                return 1
        t2 = run_tier2(
            db_path=Path(args.db),
            gt_path=Path(args.gt),
            bmp_dir=Path(args.bmp_dir),
            extra_bmp_dirs=extra_bmp if extra_bmp else None,
            overlay_dir=overlay_dir,
            skip_shape=args.skip_shape,
            verbose=True,
            confirmed_mapping_path=confirmed_map_path,
        )
        if t2.skipped_reason:
            print(f"  SKIPPED: {t2.skipped_reason}")
        else:
            print(f"  Recall: {t2.recall:.1%}  |  Precision: {t2.precision:.1%}")

    print("\n=== Generating reports ===")
    paths = write_reports(freeze, t1, t2, out_dir)
    for label, path in paths.items():
        print(f"  {label}: {path}")

    elapsed = time.monotonic() - t_start
    c = t1.coverage
    d = t1.dedup
    g = t1.efd_gate

    print("\n─── Summary ───────────────────────────────────────────")
    print(f"  Pipeline: {freeze.fingerprint}")
    print(
        f"  Coverage : {c.good_crop}/{c.total - c.excluded - c.needs_manual_crop} good-crop | "
        f"{c.missing_crop} missing"
    )
    print(
        f"  Dedup    : {d.n_exact_collisions} exact | {d.n_near_collisions} near-dup collisions"
    )
    print(f"  EFD gate : {g.n_pass}/{g.n_checked} PASS ({g.n_fail} fail)")
    if t1.seeded_tests:
        all_pass = all(t1.seeded_tests.values())
        print(
            f"  Tests    : {'ALL PASS' if all_pass else 'SOME FAIL'} "
            f"({sum(t1.seeded_tests.values())}/{len(t1.seeded_tests)})"
        )
    if t2 is not None and not t2.skipped_reason:
        al = t2.alignment
        print(
            f"  Tier 2   : recall={t2.recall:.1%} precision={t2.precision:.1%} "
            f"matched={len(al.matched) if al else 0}"
        )
    print(f"  Elapsed  : {elapsed:.1f}s")
    print("────────────────────────────────────────────────────────")

    # Return non-zero exit if any hard failures
    hard_fail = (
        c.missing_crop > 0
        or d.n_exact_collisions > 0
        or (t1.seeded_tests and not all(t1.seeded_tests.values()))
    )
    return 1 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
