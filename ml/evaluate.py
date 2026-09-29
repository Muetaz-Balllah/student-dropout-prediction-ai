"""Cross-validation, tuning, calibration, threshold choice and test metrics.

Owner: Mohammed Elkharraz (main), Abdulqadir (threshold + selection rules)

Instructor rules applied here: compare against a baseline, choose the
threshold on out-of-fold training predictions (never the test set), and report
recall, precision, AUPRC and calibration - not accuracy alone.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from ml.config import HIGH_RISK_CUTOFF, LOW_RISK_CUTOFF, N_BOOTSTRAP, N_CV_FOLDS, N_SEARCH_ITER, RANDOM_STATE

CV = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
# zero_division=0: the Dummy baseline never predicts Dropout, which is a score of 0, not an error.
SCORING = {"AUPRC": "average_precision", "ROC_AUC": "roc_auc", "Brier": "neg_brier_score",
           "F1": "f1", "Recall": "recall", "Precision": make_scorer(precision_score, zero_division=0),
           "Accuracy": "accuracy"}


def cv_scores(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Mean (and AUPRC spread) of every metric across the 5 folds at threshold 0.5."""
    start = time.perf_counter()
    scores = cross_validate(model, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    row = {name: float(scores[f"test_{name}"].mean()) for name in SCORING}
    row["Brier"] = -row["Brier"]
    row["AUPRC_sd"] = float(scores["test_AUPRC"].std())
    row["fit_seconds"] = round(time.perf_counter() - start, 1)
    return row


def tune(model: Any, space: dict[str, list], X: pd.DataFrame, y: pd.Series) -> tuple[Any, dict, dict]:
    """Random search on AUPRC. Returns (best estimator, best params, its CV scores)."""
    if not space:
        return clone(model).fit(X, y), {}, cv_scores(model, X, y)
    n_grid = int(np.prod([len(v) for v in space.values()]))
    start = time.perf_counter()
    search = RandomizedSearchCV(model, space, n_iter=min(N_SEARCH_ITER, n_grid), scoring=SCORING,
                                refit="AUPRC", cv=CV, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X, y)
    i = search.best_index_
    row = {name: float(search.cv_results_[f"mean_test_{name}"][i]) for name in SCORING}
    row["Brier"] = -row["Brier"]
    row["AUPRC_sd"] = float(search.cv_results_["std_test_AUPRC"][i])
    row["fit_seconds"] = round(time.perf_counter() - start, 1)
    params = {k.replace("model__estimator__", "").replace("model__", ""): _plain(v) for k, v in search.best_params_.items()}
    return search.best_estimator_, params, row


def _plain(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def out_of_fold(model: Any, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    return cross_val_predict(model, X, y, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]


def calibrated(model: Any) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(clone(model), method="isotonic", cv=5)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The cutoff that maximises Dropout F1 (a missed dropout = a false alarm)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    flagged = p >= threshold
    return {
        "AUPRC": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Precision": precision_score(y, flagged, zero_division=0),
        "Recall": recall_score(y, flagged),
        "F1": f1_score(y, flagged),
        "Accuracy": accuracy_score(y, flagged),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, list[float]]:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = [point_metrics(y[idx], p[idx], threshold)
            for idx in rng.integers(0, len(y), size=(N_BOOTSTRAP, len(y)))]
    q = pd.DataFrame(rows).quantile([0.025, 0.975])
    return {name: [round(float(q.loc[0.025, name]), 4), round(float(q.loc[0.975, name]), 4)] for name in q}


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def tiers(p: np.ndarray) -> np.ndarray:
    return np.where(p < LOW_RISK_CUTOFF, "Low", np.where(p >= HIGH_RISK_CUTOFF, "High", "Review"))


def tier_table(p: np.ndarray, y: np.ndarray | None = None) -> list[dict]:
    frame = pd.DataFrame({"tier": tiers(p)})
    if y is not None:
        frame["dropout"] = y
    rows = []
    for tier in ("Low", "Review", "High"):
        part = frame[frame["tier"] == tier]
        row = {"tier": tier, "n": int(len(part)), "share": round(len(part) / len(frame), 4)}
        if y is not None:
            row["actual_dropout_rate"] = round(float(part["dropout"].mean()), 4) if len(part) else None
        rows.append(row)
    return rows


def reliability(y: np.ndarray, p: np.ndarray, bins: list[float]) -> list[dict]:
    bucket = pd.cut(p, bins, right=False)
    table = (pd.DataFrame({"bucket": bucket, "p": p, "y": y})
             .groupby("bucket", observed=True)
             .agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")))
    return [{"bin": str(k), "n": int(r.n), "predicted": round(float(r.predicted), 4),
             "actual": round(float(r.actual), 4)} for k, r in table.iterrows()]
