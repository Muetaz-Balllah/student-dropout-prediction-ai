"""SHAP explanations: global importance figures and per-student top factors.

Owner: Mohammed Elkharraz (main), Abdulqadir (assist, contribution logic)

SHAP runs on the uncalibrated tree model (``explain_model`` in the artifact).
Isotonic calibration only rescales the score monotonically, so the ranking and
direction of each feature's push are the same for the served model.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.plotstyle import BLUE, RED, plt, save


def tree_explainer(pipeline: Any):
    """TreeExplainer on the model step of a raw-feature pipeline."""
    import shap

    return shap.TreeExplainer(pipeline.named_steps["model"])


def dropout_shap_values(explainer: Any, X: pd.DataFrame) -> np.ndarray:
    """(rows, features) SHAP values for the Dropout class, whatever the library returns."""
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def top_factors(explainer: Any, row: pd.DataFrame, top_n: int = 3) -> list[dict]:
    values = dropout_shap_values(explainer, row)[0]
    order = np.argsort(-np.abs(values))[:top_n]
    return [{"feature": row.columns[i], "value": float(row.iloc[0, i]), "shap_value": float(values[i]),
             "direction": "increases risk" if values[i] > 0 else "decreases risk"} for i in order]


def global_figures(explainer: Any, X: pd.DataFrame, checkpoint: str, model_name: str) -> dict[str, float]:
    """Beeswarm + mean |SHAP| bar chart; returns the top-15 mean |SHAP| values."""
    import shap

    values = dropout_shap_values(explainer, X)
    importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(values, X, max_display=15, show=False, plot_size=None)
    fig = plt.gcf()
    fig.set_size_inches(8.5, 6.2)
    fig.axes[0].set_title(f"SHAP summary - {model_name} ({checkpoint}): red = high feature value")
    save(fig, f"shap_beeswarm_{checkpoint}")

    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.barh(top.index, top.values, color=[RED if i >= len(top) - 3 else BLUE for i in range(len(top))])
    ax.set_xlabel("mean |SHAP value| (impact on dropout log-odds)")
    ax.set_title(f"Global feature importance - {model_name} ({checkpoint})")
    save(fig, f"shap_importance_{checkpoint}")

    # One worked example: the highest-risk test student, for the report's local explanation.
    idx = int(np.argmax(values.sum(axis=1)))
    local = pd.Series(values[idx], index=X.columns)
    local = local.reindex(local.abs().sort_values(ascending=False).index)[:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([f"{c} = {X.iloc[idx][c]:g}" for c in local.index], local.values,
            color=[RED if v > 0 else BLUE for v in local.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP value (red pushes toward dropout, blue away)")
    ax.set_title(f"Local explanation - one high-risk test student ({checkpoint})")
    save(fig, f"shap_local_{checkpoint}")
    return {k: round(float(v), 4) for k, v in importance.head(15).items()}
