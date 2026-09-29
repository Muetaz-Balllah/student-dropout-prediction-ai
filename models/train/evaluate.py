"""Cross-validation, calibration, test metrics, tiers, and feature importance."""
from __future__ import annotations

from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from config import (
    CV_SCORING,
    HIGH_RISK_CUTOFF,
    LOW_RISK_CUTOFF,
    N_BOOTSTRAP,
    N_SEARCH_ITER,
    RANDOM_STATE,
)


def build_dummy_model() -> DummyClassifier:
    """Predicts the training class prior for every student."""
    return DummyClassifier(strategy="prior")


def cross_validate_models(
    models: dict[str, Any], X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> pd.DataFrame:
    """Score each named model and collect AUPRC, ROC-AUC, and Brier."""
    rows = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING, n_jobs=1)
        rows[name] = {
            "AUPRC": scores["test_AUPRC"].mean(),
            "AUPRC_sd": scores["test_AUPRC"].std(),
            "ROC_AUC": scores["test_ROC_AUC"].mean(),
            "Brier": -scores["test_Brier"].mean(),
        }
    return pd.DataFrame(rows).T.round(4)


def tune_model(
    base_model: Any,
    search_space: dict[str, list],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> RandomizedSearchCV:
    """Random search over `search_space`, refitting the best-AUPRC configuration."""
    n_iter = min(N_SEARCH_ITER, int(np.prod([len(values) for values in search_space.values()])))
    search = RandomizedSearchCV(
        base_model,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring=CV_SCORING,
        refit="AUPRC",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(X, y)
    return search


def summarize_search(search: RandomizedSearchCV) -> dict[str, float]:
    """Pull the CV scores of a search's best configuration into a plain dict."""
    best_index = search.best_index_
    return {
        "AUPRC": search.cv_results_["mean_test_AUPRC"][best_index],
        "AUPRC_sd": search.cv_results_["std_test_AUPRC"][best_index],
        "ROC_AUC": search.cv_results_["mean_test_ROC_AUC"][best_index],
        "Brier": -search.cv_results_["mean_test_Brier"][best_index],
    }


def mean_average_precision(model: Any, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> float:
    scores = cross_validate(model, X, y, cv=cv, scoring="average_precision")
    return float(scores["test_score"].mean())


def get_out_of_fold_probabilities(model: Any, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> np.ndarray:
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def find_best_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    """The probability cutoff that maximizes F1 for the Dropout class."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_index = int(np.argmax(f1_scores))
    return float(thresholds[best_index]), {
        "precision": precision[best_index],
        "recall": recall[best_index],
        "f1": f1_scores[best_index],
    }


def calibrate_and_pick_threshold(
    tuned_estimator: Any, X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold
) -> tuple[float, pd.DataFrame]:
    """Compare raw and isotonic out-of-fold scores, then pick a threshold on the calibrated ones."""
    from sklearn.base import clone

    raw_scores = get_out_of_fold_probabilities(clone(tuned_estimator), X_train, y_train, cv)
    calibrated_scores = get_out_of_fold_probabilities(
        CalibratedClassifierCV(clone(tuned_estimator), method="isotonic", cv=5),
        X_train,
        y_train,
        cv,
    )
    comparison = pd.DataFrame(
        {
            "uncalibrated": [
                average_precision_score(y_train, raw_scores),
                roc_auc_score(y_train, raw_scores),
                brier_score_loss(y_train, raw_scores),
            ],
            "isotonic": [
                average_precision_score(y_train, calibrated_scores),
                roc_auc_score(y_train, calibrated_scores),
                brier_score_loss(y_train, calibrated_scores),
            ],
        },
        index=["AUPRC", "ROC_AUC", "Brier"],
    ).round(4)
    threshold, details = find_best_threshold(y_train, calibrated_scores)
    print(
        f"  balanced threshold: {threshold:.3f} | precision {details['precision']:.3f} "
        f"| recall {details['recall']:.3f} | F1 {details['f1']:.3f}"
    )
    return threshold, comparison


def compute_point_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predicted_positive = probabilities >= threshold
    return {
        "AUPRC": average_precision_score(y_true, probabilities),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Brier": brier_score_loss(y_true, probabilities),
        "Precision": precision_score(y_true, predicted_positive),
        "Recall": recall_score(y_true, predicted_positive),
        "F1": f1_score(y_true, predicted_positive),
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    n_rows = len(y_true)
    resample_indices = rng.integers(0, n_rows, size=(n_bootstrap, n_rows))
    bootstrap_scores = pd.DataFrame(
        [compute_point_metrics(y_true[idx], probabilities[idx], threshold) for idx in resample_indices]
    )
    return bootstrap_scores.quantile([0.025, 0.975]).rename(index={0.025: "ci_low", 0.975: "ci_high"})


def evaluate_on_test_set(
    final_model: Any, X_test: pd.DataFrame, y_test: np.ndarray, threshold: float
) -> tuple[np.ndarray, pd.DataFrame, tuple[int, int, int, int]]:
    """Score an already-fitted model on the held-out test set."""
    probabilities = final_model.predict_proba(X_test)[:, 1]
    point_estimate = pd.Series(compute_point_metrics(y_test, probabilities, threshold))
    intervals = bootstrap_confidence_intervals(y_test, probabilities, threshold)
    result_table = pd.DataFrame(
        {"test": point_estimate, "ci_low": intervals.loc["ci_low"], "ci_high": intervals.loc["ci_high"]}
    ).round(4)
    tn, fp, fn, tp = confusion_matrix(y_test, probabilities >= threshold).ravel()
    return probabilities, result_table, (int(tn), int(fp), int(fn), int(tp))


def reliability_table(y_true: np.ndarray, probabilities: np.ndarray, bins: list[float]) -> pd.DataFrame:
    bucket = pd.cut(probabilities, bins, right=False)
    return (
        pd.DataFrame({"bucket": bucket, "predicted": probabilities, "actual": y_true})
        .groupby("bucket", observed=True)
        .agg(n=("actual", "size"), mean_predicted_risk=("predicted", "mean"), actual_dropout_rate=("actual", "mean"))
        .round(3)
    )


def plot_reliability_curve(table: pd.DataFrame, title: str, ax: plt.Axes) -> None:
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(table["mean_predicted_risk"], table["actual_dropout_rate"], "o-", label="observed")
    ax.set_xlabel("mean predicted risk")
    ax.set_ylabel("actual dropout rate")
    ax.set_title(title)
    ax.legend()


def assign_risk_tier(probabilities: np.ndarray, low_cutoff: float, high_cutoff: float) -> np.ndarray:
    return np.where(probabilities < low_cutoff, "Low", np.where(probabilities >= high_cutoff, "High", "Review"))


def tier_breakdown_with_ground_truth(probabilities: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    tiers = assign_risk_tier(probabilities, LOW_RISK_CUTOFF, HIGH_RISK_CUTOFF)
    table = (
        pd.DataFrame({"tier": tiers, "dropout": y_true})
        .groupby("tier")
        .agg(n=("dropout", "size"), actual_dropout_rate=("dropout", "mean"))
        .reindex(["Low", "Review", "High"])
        .round(3)
    )
    table["share_%"] = (100 * table["n"] / table["n"].sum()).round(1)
    return table


def tier_breakdown_without_ground_truth(probabilities: np.ndarray) -> pd.DataFrame:
    tiers = assign_risk_tier(probabilities, LOW_RISK_CUTOFF, HIGH_RISK_CUTOFF)
    table = pd.Series(tiers).value_counts().reindex(["Low", "Review", "High"]).to_frame("n")
    table["share_%"] = (100 * table["n"] / table["n"].sum()).round(1)
    return table


def native_feature_importance(fitted_estimator: Any, feature_names: list[str], top_n: int = 10) -> pd.Series:
    return (
        pd.Series(fitted_estimator.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
    )


def plot_shap_summary(fitted_estimator: Any, X_sample: pd.DataFrame, title: str) -> Optional[pd.Series]:
    """Best-effort SHAP summary. Skipped when shap is missing or fails."""
    try:
        import shap

        explainer = shap.TreeExplainer(fitted_estimator)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif getattr(shap_values, "ndim", 2) == 3:
            shap_values = shap_values[:, :, 1]

        shap.summary_plot(shap_values, X_sample, max_display=15, show=False)
        plt.suptitle(title, y=1.0)
        plt.tight_layout()
        plt.show()
        return pd.Series(np.abs(shap_values).mean(axis=0), index=X_sample.columns).sort_values(ascending=False).head(10)
    except Exception as error:
        print(f"  SHAP skipped: {error!r}")
        return None
