"""Exploratory data analysis module.

Owner: Mohammed Elkharraz (main) / Abdulqadir (main, visualizations)
TODO: Statistical summaries, correlation heatmaps, class distribution plots.
TODO: Decide encoding strategy and feature selection here; update ml/config.FEATURES.
"""
from __future__ import annotations

import pandas as pd


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numeric/categorical columns."""
    return df.describe(include="all")


def class_distribution(df: pd.DataFrame, target: str) -> pd.Series:
    """Count of each target class (watch for imbalance)."""
    return df[target].value_counts()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Save/shrink a correlation heatmap to notebook figures dir."""
    raise NotImplementedError("TODO: implement with seaborn")


def plot_class_distribution(df: pd.DataFrame, target: str) -> None:
    """Save class balance plot."""
    raise NotImplementedError("TODO: implement")