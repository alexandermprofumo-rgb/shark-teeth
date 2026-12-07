"""Fingerprints the pipeline source so every validation report can be traced to an exact
code state.

The fingerprint is a SHA-256 digest of every .py file under src/shark_teeth/, sorted
by relative path, and is stored in every report.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


_SRC_ROOT = Path(__file__).parent.parent / "src" / "shark_teeth"


@dataclass
class FreezeResult:
    fingerprint: str  # 16-char hex short ID
    fingerprint_full: str  # 64-char SHA-256
    src_root: str
    file_hashes: dict[str, str] = field(default_factory=dict)  # rel_path -> sha256
    n_files: int = 0

    def as_dict(self) -> dict:
        return {
            "fingerprint": self.fingerprint,
            "fingerprint_full": self.fingerprint_full,
            "src_root": self.src_root,
            "n_files": self.n_files,
            "file_hashes": self.file_hashes,
        }


def compute_freeze(src_root: Path = _SRC_ROOT) -> FreezeResult:
    """Hash every .py file under src_root and combine into a single fingerprint."""
    files = sorted(src_root.rglob("*.py"))
    file_hashes: dict[str, str] = {}
    combined = hashlib.sha256()
    for f in files:
        rel = f.relative_to(src_root).as_posix()
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        file_hashes[rel] = h
        combined.update(rel.encode())
        combined.update(h.encode())

    full = combined.hexdigest()
    return FreezeResult(
        fingerprint=full[:16],
        fingerprint_full=full,
        src_root=str(src_root),
        file_hashes=file_hashes,
        n_files=len(files),
    )


def save_freeze(result: FreezeResult, out_path: Path) -> None:
    out_path.write_text(json.dumps(result.as_dict(), indent=2))


def load_freeze(freeze_path: Path) -> FreezeResult:
    data = json.loads(freeze_path.read_text())
    return FreezeResult(**data)


def assert_unchanged(freeze_path: Path, src_root: Path = _SRC_ROOT) -> None:
    """Raise RuntimeError if the current source tree differs from the frozen state."""
    saved = load_freeze(freeze_path)
    current = compute_freeze(src_root)
    if current.fingerprint_full != saved.fingerprint_full:
        raise RuntimeError(
            f"Pipeline source has changed since freeze!\n"
            f"  Frozen : {saved.fingerprint}\n"
            f"  Current: {current.fingerprint}\n"
            "Re-run with --freeze to update, or restore the frozen source."
        )
