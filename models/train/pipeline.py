"""Run the shared dropout pipeline for one model spec and both checkpoints."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from artifacts import predict_risk_from_artifact, save_model_artifact
from config import CHECKPOINTS, CV, OUTPUT_DIR, RELIABILITY_BINS
from data import (
    TrainingData,
    categorical_columns_in,
    feature_list_for_checkpoint,
    load_training_data,
)
from evaluate import (
    build_dummy_model,
    calibrate_and_pick_threshold,
    cross_validate_models,
    evaluate_on_test_set,
    mean_average_precision,
    native_feature_importance,
    reliability_table,
    summarize_search,
    tier_breakdown_with_ground_truth,
    tier_breakdown_without_ground_truth,
    tune_model,
)
from models.base import ModelSpec


@dataclass
class CheckpointResult:
    name: str
    model_name: str
    features: list[str]
    categorical_features: list[str]
    y_test: np.ndarray
    baseline_scores: Optional[pd.DataFrame] = None
    tuned_scores: Optional[pd.DataFrame] = None
    threshold: Optional[float] = None
    calibration_comparison: Optional[pd.DataFrame] = None
    final_model: Optional[Any] = None
    test_probabilities: Optional[np.ndarray] = None
    test_results: Optional[pd.DataFrame] = None
    confusion_matrix: Optional[tuple[int, int, int, int]] = None
    enrolled_probabilities: Optional[np.ndarray] = None
    artifact_path: Optional[Path] = None
    tuned_estimator: Optional[Any] = field(default=None)


def run_checkpoint(spec: ModelSpec, data: TrainingData, checkpoint: str) -> CheckpointResult:
    """Train, evaluate, and save one model at one checkpoint."""
    print(f"\n{'=' * 80}\nCHECKPOINT: {checkpoint} | MODEL: {spec.name}\n{'=' * 80}")

    features = feature_list_for_checkpoint(data.df, checkpoint, data.second_sem_columns)
    categorical_features = categorical_columns_in(features)
    category_source = data.df[features]
    X_train = spec.prepare(data.X_train_full[features], categorical_features, category_source)
    X_test = spec.prepare(data.X_test_full[features], categorical_features, category_source)
    X_enrolled = spec.prepare(data.unlabeled[features], categorical_features, category_source)
    result = CheckpointResult(
        name=checkpoint,
        model_name=spec.name,
        features=features,
        categorical_features=categorical_features,
        y_test=data.y_test.values,
    )
    print(f"{len(features)} features ({len(categorical_features)} categorical)")

    baseline_models = {
        "Dummy": build_dummy_model(),
        spec.name: spec.build(categorical_features),
    }
    dummy_scores = cross_validate_models({"Dummy": baseline_models["Dummy"]}, data.X_train_full[features], data.y_train, CV)
    model_scores = cross_validate_models({spec.name: baseline_models[spec.name]}, X_train, data.y_train, CV)
    result.baseline_scores = pd.concat([dummy_scores, model_scores])
    print("\nDefault-settings cross-validation:")
    print(result.baseline_scores)

    search = tune_model(spec.build(categorical_features), spec.search_space, X_train, data.y_train, CV)
    tuned_estimator = search.best_estimator_
    result.tuned_estimator = tuned_estimator
    tuned_summary = summarize_search(search)
    result.tuned_scores = pd.DataFrame({spec.name: tuned_summary}).T.round(4)
    print(f"\nTuned cross-validation (best params: {search.best_params_}):")
    print(result.tuned_scores)

    weighted = spec.with_class_weight(tuned_estimator, data.y_train)
    imbalance_scores = cross_validate_models(
        {f"{spec.name} | none": tuned_estimator, f"{spec.name} | class-weighted": weighted},
        X_train,
        data.y_train,
        CV,
    )
    print("\nClass-imbalance strategy check:")
    print(imbalance_scores)

    sensitivity = _financial_sensitivity(spec, tuned_estimator, data, checkpoint)
    print("\nFinancial-field sensitivity (CV AUPRC):")
    print(
        f"  with Debtor/Tuition fields:    {sensitivity['AUPRC_with_financial']:.4f} "
        f"({sensitivity['n_features_with_financial']} features)"
    )
    print(
        f"  without Debtor/Tuition fields: {sensitivity['AUPRC_without_financial']:.4f} "
        f"({sensitivity['n_features_without_financial']} features)"
    )

    threshold, calibration_comparison = calibrate_and_pick_threshold(tuned_estimator, X_train, data.y_train, CV)
    result.threshold = threshold
    result.calibration_comparison = calibration_comparison
    print("\nCalibration comparison (out-of-fold):")
    print(calibration_comparison)

    final_model = CalibratedClassifierCV(tuned_estimator, method="isotonic", cv=5).fit(X_train, data.y_train)
    result.final_model = final_model
    probabilities, test_results, confusion = evaluate_on_test_set(final_model, X_test, result.y_test, threshold)
    result.test_probabilities = probabilities
    result.test_results = test_results
    result.confusion_matrix = confusion
    tn, fp, fn, tp = confusion
    print(f"\nFinal model: {spec.name} + isotonic calibration | threshold {threshold:.3f}")
    print(test_results)
    print(f"Confusion at threshold: caught={tp}, missed={fn}, false alarms={fp}, correct non-dropouts={tn}")

    reliability = reliability_table(result.y_test, probabilities, RELIABILITY_BINS)
    print("\nTest-set reliability:")
    print(reliability)

    test_tiers = tier_breakdown_with_ground_truth(probabilities, result.y_test)
    result.enrolled_probabilities = final_model.predict_proba(X_enrolled)[:, 1]
    enrolled_tiers = tier_breakdown_without_ground_truth(result.enrolled_probabilities)
    print("\nRisk tiers — test set (has ground truth):")
    print(test_tiers)
    print("\nRisk tiers — Enrolled students (no ground truth, counts only):")
    print(enrolled_tiers)

    top_importance = native_feature_importance(tuned_estimator, features)
    print(f"\nTop features ({spec.name}, native importance):")
    print(top_importance)

    artifact_path = OUTPUT_DIR / f"dropout_risk_{spec.name.lower()}_{checkpoint}.joblib"
    save_model_artifact(
        artifact_path,
        final_model,
        spec.name,
        checkpoint,
        threshold,
        features,
        spec.library_versions(),
    )
    result.artifact_path = artifact_path
    _assert_loader_matches(X_test, artifact_path, probabilities)
    print(f"\nSaved {artifact_path} | loader self-test passed")
    return result


def _financial_sensitivity(
    spec: ModelSpec, tuned_estimator: Any, data: TrainingData, checkpoint: str
) -> dict[str, float]:
    """CV AUPRC with and without Debtor / Tuition fees up to date."""
    scores = {}
    counts = {}
    for drop_financial, key in ((False, "with"), (True, "without")):
        features = feature_list_for_checkpoint(
            data.df, checkpoint, data.second_sem_columns, drop_financial=drop_financial
        )
        categorical_features = categorical_columns_in(features)
        model = spec.clone_for_columns(tuned_estimator, categorical_features)
        frame = spec.prepare(
            data.df.loc[data.y_train.index, features],
            categorical_features,
            data.df[features],
        )
        scores[key] = mean_average_precision(model, frame, data.y_train, CV)
        counts[key] = len(features)
    return {
        "n_features_with_financial": counts["with"],
        "n_features_without_financial": counts["without"],
        "AUPRC_with_financial": scores["with"],
        "AUPRC_without_financial": scores["without"],
    }


def _assert_loader_matches(X_test: pd.DataFrame, artifact_path: Path, probabilities: np.ndarray) -> None:
    reloaded = predict_risk_from_artifact(X_test, artifact_path)
    dictionary_style = X_test.rename(columns=lambda column: re.sub(r"\W+", "_", column.replace("'", "")).strip("_"))
    reloaded_dictionary_style = predict_risk_from_artifact(dictionary_style, artifact_path)
    if not np.allclose(reloaded["risk"], probabilities):
        raise AssertionError("loader mismatch after reload")
    if not np.allclose(reloaded_dictionary_style["risk"], probabilities):
        raise AssertionError("loader mismatch with renamed columns")


def format_metric_with_ci(result_table: pd.DataFrame, metric: str) -> str:
    row = result_table.loc[metric]
    return f"{row['test']:.3f} ({row['ci_low']:.3f}-{row['ci_high']:.3f})"


def build_comparison_row(result: CheckpointResult) -> dict[str, Any]:
    tn, fp, fn, tp = result.confusion_matrix
    return {
        "features": len(result.features),
        "selected model": result.model_name,
        "CV AUPRC (tuned)": round(result.tuned_scores.loc[result.model_name, "AUPRC"], 4),
        "test AUPRC (95% CI)": format_metric_with_ci(result.test_results, "AUPRC"),
        "test ROC-AUC (95% CI)": format_metric_with_ci(result.test_results, "ROC_AUC"),
        "threshold": round(result.threshold, 3),
        "precision (95% CI)": format_metric_with_ci(result.test_results, "Precision"),
        "recall (95% CI)": format_metric_with_ci(result.test_results, "Recall"),
        "F1 (95% CI)": format_metric_with_ci(result.test_results, "F1"),
        "caught / missed / false alarms": f"{tp} / {fn} / {fp}",
    }


def print_final_comparison(results: dict[str, CheckpointResult]) -> None:
    print(f"\n{'=' * 80}\nSIDE-BY-SIDE COMPARISON\n{'=' * 80}")
    comparison = pd.DataFrame({name: build_comparison_row(result) for name, result in results.items()})
    print(comparison)
    if "sem2" in results and "sem1" in results:
        auprc_cost = (
            results["sem2"].tuned_scores.loc[results["sem2"].model_name, "AUPRC"]
            - results["sem1"].tuned_scores.loc[results["sem1"].model_name, "AUPRC"]
        )
        print(f"\nCV AUPRC cost of moving from sem2 to the early sem1 checkpoint: {auprc_cost:.4f}")


def print_known_limitations() -> None:
    print(f"\n{'=' * 80}\nKNOWN LIMITATIONS\n{'=' * 80}")
    print(
        "- No time-based validation: the dataset has no cohort/year column, so\n"
        "  the random split may overstate performance on a genuinely future cohort.\n"
        "- 'Enrolled' students are unlabeled: their risk scores are reported as\n"
        "  tiers, never validated, and should not be read as predicted outcomes.\n"
        "- We don't know exactly when 'Debtor' and 'Tuition fees up to date' were\n"
        "  recorded; the financial-field check shows how much each model leans on\n"
        "  them, which matters most for the sem1 early-warning model.\n"
        "- One test split, one draw of 726 students: the bootstrap CIs show the\n"
        "  sampling noise — differences smaller than that are not evidence."
    )


def train_model(spec: ModelSpec, data: TrainingData | None = None) -> dict[str, CheckpointResult]:
    """Train `spec` at sem2 and sem1 on the same split."""
    if data is None:
        data = load_training_data()
    results = {checkpoint: run_checkpoint(spec, data, checkpoint) for checkpoint in CHECKPOINTS}
    print_final_comparison(results)
    print_known_limitations()
    return results
