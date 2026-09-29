"""Shared chart style so every figure in the report looks like one set.

Owner: Abdulqadir (visualizations)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ml.config import FIGURES_DIR  # noqa: E402

BLUE = "#193DB0"  # Samsung report heading blue
LIGHT_BLUE = "#6F8CE8"
ORANGE = "#E8743B"
GREEN = "#2E9E6A"
GREY = "#8A8F98"
RED = "#C8443C"
OUTCOME_COLORS = {"Dropout": RED, "Enrolled": ORANGE, "Graduate": GREEN}
TIER_COLORS = {"Low": GREEN, "Review": ORANGE, "High": RED}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})


def save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
