"""Reads and writes SHAPE's .nef files of normalized elliptic Fourier coefficients.

Format (CRLF line endings):
    #CONST 0 0 0 0
    #HARMO {N}
    {i}_1
      a1  b1  c1  d1        (N lines, 4 values each, format %15.7e)
      ...
    {i+1}_1
      ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class NefSample:
    name: str  # e.g. "34_1"
    coefficients: np.ndarray  # shape (N, 4): columns a, b, c, d per harmonic


@dataclass
class NefFile:
    n_harmonics: int
    samples: list[NefSample] = field(default_factory=list)

    def get_sample(self, index: int) -> NefSample | None:
        """Return sample by 1-based index (matching SHAPE's {index}_1 naming)."""
        name = f"{index}_1"
        for s in self.samples:
            if s.name == name:
                return s
        return None


def parse_nef(path: str | Path) -> NefFile:
    """Parse a SHAPE .nef file. Handles both LF and CRLF line endings."""
    text = Path(path).read_bytes().decode("ascii")
    lines = text.splitlines()

    n_harmonics = int(lines[1].split()[1])

    samples: list[NefSample] = []
    i = 2
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if re.match(r"^\d+_\d+$", line):
            name = line
            i += 1
            rows = []
            for _ in range(n_harmonics):
                vals = [float(x) for x in lines[i].split()]
                rows.append(vals)
                i += 1
            samples.append(
                NefSample(name=name, coefficients=np.array(rows, dtype=np.float64))
            )
        else:
            i += 1

    return NefFile(n_harmonics=n_harmonics, samples=samples)


def write_nef(nef: NefFile, path: str | Path) -> None:
    """Write a NefFile using SHAPE's exact format (CRLF, %15.7e coefficients)."""
    lines: list[str] = []
    lines.append("#CONST 0 0 0 0")
    lines.append(f"#HARMO {nef.n_harmonics}")
    for sample in nef.samples:
        lines.append(sample.name)
        for row in sample.coefficients:
            lines.append("".join("%15.7e" % v for v in row))
    content = "\r\n".join(lines) + "\r\n"
    Path(path).write_bytes(content.encode("ascii"))
