"""Draws docs/efd_synthetic.png, a synthetic tooth outline with its elliptic Fourier
fits at 3, 8 and 20 harmonics.

Uses the pipeline's own contour extraction and Kuhl-Giardina coefficients, so it
runs without any lab data. Needs matplotlib in addition to the requirements.

    PYTHONPATH=src python docs/make_figure.py
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shark_teeth.efd import _extract_tooth_contour, compute_efd_raw

# The same outline as tests/test_synthetic_tooth.py: a crown with two lateral
# cusplets on a wider root.
TOOTH = np.array(
    [
        (200, 40),
        (230, 200),
        (262, 182),
        (270, 230),
        (330, 260),
        (340, 320),
        (60, 320),
        (70, 260),
        (130, 230),
        (138, 182),
        (170, 200),
    ],
    dtype=np.int32,
)


def reconstruct(coeffs: np.ndarray, center: np.ndarray, n: int = 400) -> np.ndarray:
    t = np.linspace(0, 1, n)
    k = np.arange(1, len(coeffs) + 1)[:, None]
    cos, sin = np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)
    a, b, c, d = coeffs.T
    x = center[0] + (a[:, None] * cos + b[:, None] * sin).sum(axis=0)
    y = center[1] + (c[:, None] * cos + d[:, None] * sin).sum(axis=0)
    return np.column_stack([x, y])


def main() -> None:
    img = np.full((400, 400), 255, np.uint8)
    cv2.fillPoly(img, [TOOTH], 0)
    contour, _, _ = _extract_tooth_contour(img)
    contour = contour.reshape(-1, 2).astype(float)
    center = contour.mean(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
    for ax, n in zip(axes, (3, 8, 20), strict=True):
        fit = reconstruct(compute_efd_raw(contour, n), center)
        ax.fill(*TOOTH.T, color="0.88", lw=0)
        ax.plot(*np.vstack([contour, contour[:1]]).T, color="black", lw=1)
        ax.plot(*fit.T, color="#0072B2", lw=1.8)
        ax.set_title(f"{n} harmonics", fontsize=11)
        ax.set_aspect("equal")
        ax.axis("off")
    axes[0].invert_yaxis()  # image rows run downward; shared by all three
    fig.suptitle(
        "Synthetic tooth outline (black) and its elliptic Fourier fit (blue)",
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(__file__).with_name("efd_synthetic.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
