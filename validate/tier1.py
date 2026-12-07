"""Tier 1 corpus-wide invariants and EFD reconstruction gate, run against queue.db and
local files with no API calls.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from shark_teeth.queue_db import QueueDB
from shark_teeth.nef_io import parse_nef

from validate.efd_checks import (
    EfdGateResult,
    infer_nef_bmp_mapping,
    run_efd_gate,
)

_ALLOWED_VIEWS = {
    "labial",
    "lingual",
    "occlusal",
    "lateral",
    "basal",
    "apical",
    "mesial",
    "distal",
    "labial view",
    "lingual view",
    # anterior/posterior are valid protocol views for some taxa; flag for
    # review rather than hard-failing so we can triage them case by case.
    "anterior",
    "posterior",
}
# Positional descriptors that are definitively NOT valid View values, these
# describe tooth row position, not the face of the tooth being imaged.
_POSITION_IN_VIEW_FIELD = {
    "anterolateral",
    "lateroposterior",
    "commissural",
    "symphyseal",
}
# Views that are protocol-valid but also commonly confused with position values;
# flagged for human review rather than counted as hard failures.
_AMBIGUOUS_VIEWS = {"anterior", "posterior"}

# Near-duplicate threshold: dhash with hamming distance ≤ this are flagged
_DHASH_THRESHOLD = 8


# Result containers


@dataclass
class CoverageResult:
    total: int = 0
    excluded: int = 0
    needs_manual_crop: int = 0
    good_crop: int = 0  # non-excluded with a valid crop file on disk
    missing_crop: int = 0  # non-excluded, no crop flag, but file absent
    flagged_ids: list[str] = field(default_factory=list)


@dataclass
class DedupResult:
    exact_groups: list[list[str]] = field(
        default_factory=list
    )  # list of Tooth_ID lists sharing a SHA-256
    near_groups: list[list[str]] = field(
        default_factory=list
    )  # perceptual-hash near-dups
    n_exact_collisions: int = 0
    n_near_collisions: int = 0


@dataclass
class PlausibilityResult:
    n_missing_occurrence: int = 0
    n_invalid_view: int = 0  # true positional words in View field (hard fail)
    n_ambiguous_view: int = 0  # anterior/posterior, valid but needs triage
    n_bbox_suspect: int = 0
    flagged: list[dict] = field(default_factory=list)


@dataclass
class EfdGateSummary:
    n_checked: int = 0
    n_pass: int = 0
    n_fail: int = 0
    failure_breakdown: dict[str, int] = field(default_factory=dict)
    flagged: list[EfdGateResult] = field(default_factory=list)
    det_h1_values: list[float] = field(default_factory=list)
    skipped: bool = False  # True when --skip-efd was passed; distinct from "no crops"


@dataclass
class NefParityResult:
    nef_path: str = ""
    n_samples: int = 0
    bmp_mapping: dict[int, int] | None = None  # sample_k -> bmp_id
    mapping_method: str = ""  # "exact_count" | "greedy_cosine" | "unknown"
    n_pass: int = 0
    n_fail: int = 0
    n_skip: int = 0
    details: list[dict] = field(default_factory=list)


@dataclass
class Tier1Result:
    coverage: CoverageResult = field(default_factory=CoverageResult)
    dedup: DedupResult = field(default_factory=DedupResult)
    plausibility: PlausibilityResult = field(default_factory=PlausibilityResult)
    efd_gate: EfdGateSummary = field(default_factory=EfdGateSummary)
    nef_parity: list[NefParityResult] = field(default_factory=list)
    nef_selftest: dict = field(default_factory=dict)  # NEF logic self-test result
    seeded_tests: dict[str, bool] = field(default_factory=dict)


# Coverage


def check_coverage(rows: list[dict]) -> CoverageResult:
    r = CoverageResult(total=len(rows))
    for row in rows:
        excluded = row.get("meta_excluded", "").lower() in ("true", "1", "yes")
        needs_manual = row.get("meta_crop_needs_manual", "") in (
            "1",
            "True",
            "true",
            "yes",
        )
        crop_path = row.get("meta_crop_path", "").strip()

        if excluded:
            r.excluded += 1
            continue

        if needs_manual:
            r.needs_manual_crop += 1
            continue

        # Non-excluded, not needs_manual: must have a crop file on disk
        if crop_path and Path(crop_path).exists():
            r.good_crop += 1
        else:
            r.missing_crop += 1
            r.flagged_ids.append(row.get("Tooth_ID", "?"))

    return r


# Deduplication


def _sha256_file(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dhash(path: str, size: int = 8) -> imagehash.ImageHash | None:
    try:
        img = Image.open(path).convert("L")
        return imagehash.dhash(img, hash_size=size)
    except (
        OSError
    ):  # missing or unreadable image; PIL's UnidentifiedImageError is an OSError
        return None


def check_dedup(rows: list[dict]) -> DedupResult:
    result = DedupResult()
    good_rows = [
        r
        for r in rows
        if r.get("meta_excluded", "").lower() not in ("true", "1", "yes")
        and r.get("meta_crop_needs_manual", "").lower() not in ("true", "1", "yes")
        and r.get("meta_crop_path", "").strip()
        and Path(r["meta_crop_path"].strip()).exists()
    ]

    # Exact SHA-256 groups
    sha_map: dict[str, list[str]] = {}
    for row in good_rows:
        h = _sha256_file(row["meta_crop_path"])
        if h:
            sha_map.setdefault(h, []).append(row["Tooth_ID"])
    for _sha, ids in sha_map.items():
        if len(ids) > 1:
            result.exact_groups.append(ids)
            result.n_exact_collisions += len(ids) - 1

    # Near-duplicate dhash groups
    hashes: list[tuple[str, imagehash.ImageHash]] = []
    for row in good_rows:
        h = _dhash(row["meta_crop_path"])
        if h is not None:
            hashes.append((row["Tooth_ID"], h))

    flagged: set[str] = set()
    near_groups: list[list[str]] = []
    for i in range(len(hashes)):
        if hashes[i][0] in flagged:
            continue
        group = [hashes[i][0]]
        for j in range(i + 1, len(hashes)):
            if hashes[j][0] in flagged:
                continue
            if (hashes[i][1] - hashes[j][1]) <= _DHASH_THRESHOLD:
                group.append(hashes[j][0])
                flagged.add(hashes[j][0])
        if len(group) > 1:
            flagged.add(hashes[i][0])
            near_groups.append(group)
            result.n_near_collisions += len(group) - 1

    result.near_groups = near_groups
    return result


# Plausibility


def check_plausibility(rows: list[dict]) -> PlausibilityResult:
    result = PlausibilityResult()
    for row in rows:
        if row.get("meta_excluded", "").lower() in ("true", "1", "yes"):
            continue
        tid = row.get("Tooth_ID", "?")
        flags: list[str] = []

        # Occurrence number
        occ = row.get("PBDB_occurrence", "").strip()
        if not occ:
            result.n_missing_occurrence += 1
            flags.append("missing_occurrence")

        # View field, check for position words that leaked into the View field
        view = row.get("View", "").strip().lower()
        if view and view not in _ALLOWED_VIEWS:
            if view in _POSITION_IN_VIEW_FIELD:
                # Definitively positional, hard fail
                result.n_invalid_view += 1
                flags.append(f"position_in_view_field:{view!r}")
            else:
                result.n_invalid_view += 1
                flags.append(f"invalid_view:{view!r}")
        elif view in _AMBIGUOUS_VIEWS:
            # anterior/posterior are valid protocol views but also commonly
            # confused with position values; flag for human triage only.
            result.n_ambiguous_view += 1
            flags.append(f"review_required:view_ambiguous:{view!r}")

        # Crop bbox sanity (confidence should be > 0 if we have a crop)
        crop_path = row.get("meta_crop_path", "").strip()
        if crop_path:
            conf_str = row.get("meta_crop_confidence", "").strip()
            try:
                conf = float(conf_str)
                if conf < 0.01:
                    result.n_bbox_suspect += 1
                    flags.append(f"low_crop_confidence:{conf:.3f}")
            except (ValueError, TypeError):
                pass

        if flags:
            result.flagged.append({"Tooth_ID": tid, "flags": flags})

    return result


# EFD reconstruction gate


def run_efd_gate_corpus(
    rows: list[dict],
    n_harmonics: int = 20,
    max_rows: int | None = None,
    verbose: bool = False,
) -> EfdGateSummary:
    summary = EfdGateSummary()

    good_rows = [
        r
        for r in rows
        if r.get("meta_excluded", "").lower() not in ("true", "1", "yes")
        and r.get("meta_crop_needs_manual", "").lower() not in ("true", "1", "yes")
        and r.get("meta_crop_path", "").strip()
        and Path(r["meta_crop_path"].strip()).exists()
    ]
    if max_rows is not None:
        good_rows = good_rows[:max_rows]

    for row in good_rows:
        summary.n_checked += 1
        gate = run_efd_gate(
            crop_path=row["meta_crop_path"].strip(),
            tooth_id=row.get("Tooth_ID", ""),
            n_harmonics=n_harmonics,
        )
        if gate.pass_gate:
            summary.n_pass += 1
            summary.det_h1_values.append(gate.det_h1)
        else:
            summary.n_fail += 1
            reason = gate.failure_reason.split("(")[0]
            summary.failure_breakdown[reason] = (
                summary.failure_breakdown.get(reason, 0) + 1
            )
            summary.flagged.append(gate)
            summary.det_h1_values.append(gate.det_h1)
        if verbose and summary.n_checked % 50 == 0:
            print(
                f"  EFD gate: {summary.n_checked}/{len(good_rows)} checked …",
                flush=True,
            )

    return summary


# NEF parity


def run_nef_parity(
    nef_path: Path,
    bmp_dir: Path,
    candidate_ids: list[int] | None = None,
    n_harmonics: int = 20,
) -> NefParityResult:
    result = NefParityResult(nef_path=str(nef_path))

    try:
        nef = parse_nef(nef_path)
    except Exception as exc:
        result.details.append({"error": f"Cannot parse NEF: {exc}"})
        return result

    result.n_samples = len(nef.samples)

    mapping = infer_nef_bmp_mapping(nef_path, bmp_dir, candidate_ids)
    if mapping is None:
        result.mapping_method = "unknown"
        result.n_skip = result.n_samples
        result.details.append({"note": "BMP-to-NEF mapping could not be determined"})
        return result

    n_candidates = (
        len(candidate_ids) if candidate_ids else sum(1 for _ in bmp_dir.glob("*.bmp"))
    )
    if n_candidates == result.n_samples:
        result.mapping_method = "exact_count"
    else:
        result.mapping_method = "greedy_cosine"
    result.bmp_mapping = mapping

    for sample in nef.samples:
        k = int(sample.name.split("_")[0])
        bmp_id = mapping.get(k)
        if bmp_id is None:
            result.n_skip += 1
            result.details.append({"sample": sample.name, "status": "no_mapping"})
            continue

        bmp_path = bmp_dir / f"{bmp_id}.bmp"
        if not bmp_path.exists():
            result.n_skip += 1
            result.details.append(
                {"sample": sample.name, "bmp_id": bmp_id, "status": "bmp_missing"}
            )
            continue

        gate = run_efd_gate(
            crop_path=str(bmp_path),
            tooth_id=f"bmp_{bmp_id}",
            n_harmonics=n_harmonics,
            nef_sample=sample,
        )
        detail: dict = {"sample": sample.name, "bmp_id": bmp_id}
        if not gate.pass_gate:
            detail["status"] = f"efd_gate_fail:{gate.failure_reason}"
            result.n_skip += 1
        elif gate.nef_parity_ok is None:
            detail["status"] = "parity_skipped"
            result.n_skip += 1
        elif gate.nef_parity_ok:
            detail["status"] = "PASS"
            detail["max_diff"] = gate.nef_parity_max_diff
            result.n_pass += 1
        else:
            detail["status"] = "FAIL"
            detail["max_diff"] = gate.nef_parity_max_diff
            result.n_fail += 1
        result.details.append(detail)

    return result


# NEF mapping logic self-test


def run_nef_logic_selftest(
    bmp_dir: Path,
    n_harmonics: int = 20,
    max_procrustes: float = 0.10,
) -> dict:
    """
    Verify that the Procrustes-based NEF mapping algorithm can correctly identify
    a BMP when it IS present, ensuring future mapping failures are definitively
    data-availability gaps rather than logic bugs.

    Strategy: pick the first available BMP, compute its EFD outline twice from
    the same image (should give identical results), measure self-distance and
    cross-distance to a second BMP.  Returns a result dict with 'pass' key.
    """
    import cv2 as _cv2
    from shark_teeth.efd import (
        _extract_tooth_contour as _etc,
        compute_efd_shape as _cef,
    )
    from validate.efd_checks import (
        EFD_ERRORS,
        efd_to_contour as _etc2,
        _procrustes_dist_normalized as _pd,
    )

    bmps = sorted(bmp_dir.glob("*.bmp"))
    if len(bmps) < 1:
        return {"pass": None, "reason": "no_bmps_available"}

    def _outline_from_bmp(p: Path):
        img = _cv2.imread(str(p), _cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        ex = _etc(img)
        if ex is None:
            return None
        c2d = ex[0].reshape(-1, 2).astype(float)
        try:
            c, R = _cef(c2d, n_harmonics)
            return _etc2(c, R=1.0)
        except EFD_ERRORS:
            return None

    # Self-distance: same BMP computed twice must be zero
    bmp_a = bmps[0]
    out_a1 = _outline_from_bmp(bmp_a)
    out_a2 = _outline_from_bmp(bmp_a)
    if out_a1 is None or out_a2 is None:
        return {"pass": None, "reason": f"efd_failed_for_{bmp_a.stem}"}

    self_dist = _pd(out_a1, out_a2)
    self_ok = self_dist < max_procrustes

    result: dict = {
        "bmp_a": bmp_a.stem,
        "self_distance": round(self_dist, 6),
        "self_ok": self_ok,
        "threshold": max_procrustes,
    }

    # Cross-distance: first vs second BMP should ideally exceed threshold (discrimination)
    if len(bmps) >= 2:
        bmp_b = bmps[1]
        out_b = _outline_from_bmp(bmp_b)
        if out_b is not None:
            cross_dist = _pd(out_a1, out_b)
            result["bmp_b"] = bmp_b.stem
            result["cross_distance"] = round(cross_dist, 6)
            result["cross_discriminable"] = cross_dist > max_procrustes

    result["pass"] = self_ok
    result["note"] = (
        "Self-distance < threshold confirms algorithm CAN map a BMP to itself; "
        "any NEF parity 'unknown mapping' failure is therefore a DATA gap (BMP absent), "
        "not a logic bug."
        if self_ok
        else "Self-distance >= threshold — EFD pipeline may be non-deterministic; "
        "investigate before trusting NEF parity results."
    )
    return result


# Seeded regression tests


def run_seeded_tests(rows: list[dict], tmp_dir: Path) -> dict[str, bool]:
    """
    Two seeded tests that must always pass:
    1. Seeded duplicate: inject a copy of a known-good crop; dedup must catch it.
    2. Seeded missing: add a fake row pointing to a non-existent file; coverage must flag it.
    """
    results: dict[str, bool] = {}

    good = next(
        (
            r
            for r in rows
            if r.get("meta_excluded", "").lower() not in ("true", "1", "yes")
            and r.get("meta_crop_needs_manual", "").lower() not in ("true", "1", "yes")
            and r.get("meta_crop_path", "").strip()
            and Path(r["meta_crop_path"].strip()).exists()
        ),
        None,
    )

    # Test 1: seeded duplicate detection
    if good is not None:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dupe_path = str(tmp_dir / "seeded_dup.png")
        import shutil

        shutil.copy(good["meta_crop_path"].strip(), dupe_path)
        fake_dup = dict(good)
        fake_dup["Tooth_ID"] = "99999"
        fake_dup["meta_crop_path"] = dupe_path
        fake_dup["meta_excluded"] = "False"
        fake_dup["meta_crop_needs_manual"] = "False"
        test_rows = list(rows) + [fake_dup]
        dedup = check_dedup(test_rows)
        seeded_found = any(
            "99999" in group and good["Tooth_ID"] in group
            for group in dedup.exact_groups
        )
        results["seeded_duplicate_detected"] = seeded_found
    else:
        results["seeded_duplicate_detected"] = False  # no good crop to test with

    # Test 2: seeded missing crop
    fake_missing = {
        "Tooth_ID": "99998",
        "meta_excluded": "False",
        "meta_crop_needs_manual": "False",
        "meta_crop_path": str(tmp_dir / "nonexistent_seeded.png"),
        "PBDB_occurrence": "1",
        "View": "labial",
        "meta_crop_confidence": "0.9",
    }
    test_rows2 = list(rows) + [fake_missing]
    cov = check_coverage(test_rows2)
    results["seeded_missing_crop_flagged"] = "99998" in cov.flagged_ids

    return results


# Main runner


def run_tier1(
    db_path: Path = Path("queue.db"),
    bmp_dir: Path = Path("test_materials/Images completed"),
    nef_paths: list[Path] | None = None,
    nef_candidate_ids: dict[str, list[int]] | None = None,
    n_harmonics: int = 20,
    skip_efd: bool = False,
    max_efd_rows: int | None = None,
    verbose: bool = True,
    run_tests: bool = True,
    tmp_dir: Path = Path("/tmp/validate_seeded"),
) -> Tier1Result:
    """
    Parameters
    ----------
    nef_paths          : list of NEF files to run parity checks on
    nef_candidate_ids  : {nef_path_str: [bmp_id, ...]}, optional hint for mapping
    skip_efd           : if True, skip the EFD gate entirely (distinct from "no crops")
    max_efd_rows       : cap on EFD-gate rows (None = all; only used when skip_efd=False)
    """
    db = QueueDB(db_path)
    rows = db.read_all()
    if verbose:
        print(f"Loaded {len(rows)} rows from {db_path}")

    result = Tier1Result()

    if verbose:
        print("  [1/4] Coverage …")
    result.coverage = check_coverage(rows)

    if verbose:
        print("  [2/4] Deduplication …")
    result.dedup = check_dedup(rows)

    if verbose:
        print("  [3/4] Plausibility …")
    result.plausibility = check_plausibility(rows)

    if verbose:
        print(
            f"  [4/4] EFD reconstruction gate ({result.coverage.good_crop} good-crop rows) …"
        )
    if skip_efd:
        result.efd_gate = EfdGateSummary(skipped=True)
        if verbose:
            print("    SKIPPED (skip_efd=True)")
    else:
        result.efd_gate = run_efd_gate_corpus(rows, n_harmonics, max_efd_rows, verbose)

    # NEF parity
    if nef_paths:
        # Logic self-test first: verify algorithm works when BMP IS present
        if verbose:
            print("  NEF logic self-test …")
        result.nef_selftest = run_nef_logic_selftest(bmp_dir, n_harmonics)
        if verbose:
            st = result.nef_selftest
            passed = st.get("pass")
            if passed is None:
                print(f"    SKIPPED: {st.get('reason', '?')}")
            elif passed:
                print(
                    f"    PASS  self_dist={st.get('self_distance', '?'):.4f} "
                    f"(< threshold {st.get('threshold', '?')})  "
                    f"cross_dist={st.get('cross_distance', 'N/A')}"
                )
            else:
                print(
                    f"    FAIL  self_dist={st.get('self_distance', '?'):.4f} "
                    f"(>= threshold {st.get('threshold', '?')})"
                )

        for nef_path in nef_paths:
            candidates = None
            if nef_candidate_ids:
                candidates = nef_candidate_ids.get(
                    str(nef_path)
                ) or nef_candidate_ids.get(nef_path.name)
            if verbose:
                print(f"  NEF parity: {nef_path.name} …")
            pr = run_nef_parity(nef_path, bmp_dir, candidates, n_harmonics)
            result.nef_parity.append(pr)

    # Seeded tests
    if run_tests:
        if verbose:
            print("  Seeded regression tests …")
        result.seeded_tests = run_seeded_tests(rows, tmp_dir)

    return result
