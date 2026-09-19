"""Model evaluation module.

Owner: Mohammed Elkharraz (main)
TODO: Accuracy, F1, Confusion Matrix, cross-validation.
TODO (instructor): report recall, precision, AUPRC and calibrated probability;
     select the decision threshold on validation data, not accuracy alone.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve


@dataclass
class Metrics:
    accuracy: float
    f1: float
    precision: float
    recall: float
    auc_roc: float
    auprc: float
    confusion_matrix: list

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Metrics:
    """Compute instructor-required metrics. y_score is decision-score/probability.

    TODO: finalize thresholds.
    """
    y_pred = (y_score >= threshold).astype(int)
    return Metrics(
        accuracy=accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
        auc_roc=roc_auc_score(y_true, y_score),
        auprc=average_precision_score(y_true, y_score),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
    )


def select_threshold(y_true: np.ndarray, y_score: np.ndarray, metric: str = "recall") -> float:
    """Pick decision threshold using the chosen metric on validation data.

    TODO: search thresholds; default to balanced recall/precision (outside of accuracy).
    """
    thresholds = np.arange(0.05, 1.0, 0.05)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        if metric == "recall":
            score = recall_score(y_true, y_pred)
        elif metric == "f1":
            score = f1_score(y_true, y_pred)
        else:
            score = (recall_score(y_true, y_pred) + precision_score(y_true, y_pred)) / 2
        if score > best_score:
            best_t, best_score = t, score
    return float(best_t)


def calibration_report(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> None:
    """Log/plot calibration curve (instructor: use calibrated probability)."""
    fract, mean_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="quantile")
    # TODO: persist plot and pass values to the safety/uncertainty flagging.