"""Shared plotting style, so all five figures look like one report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

# Colour-blind safe; keep these stable across all figures.
PALETTE = {
    "neural": "#0173B2",
    "vocal": "#DE8F05",
    "time": "#029E73",
    "behavior": "#CC78BC",
    "null": "#949494",
    "positive": "#D55E00",
    "encounter": "#0173B2",
}

MOUSE_COLORS = {"M7": "#0173B2", "M8": "#DE8F05"}


def use_project_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.2,
        }
    )


def save(fig, name: str, outdir: Path | None = None) -> Path:
    """Write a figure as both PDF (for LaTeX) and PNG (for quick viewing)."""
    outdir = Path(outdir) if outdir is not None else config.FIGURES_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(outdir / f"{name}.png")
    plt.close(fig)
    return pdf
