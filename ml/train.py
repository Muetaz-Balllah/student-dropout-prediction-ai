"""Train every candidate model at both prediction points and keep the best.

Owner: Mohammed Elkharraz (main) / Abdulqadir (tuning + selection)

    python -m ml.train            # full run: EDA, 16 models + 2 ensembles x 2 checkpoints
    python -m ml.train --quick    # smoke test: 3 models, no tuning

Selection rule: highest 5-fold cross-validated AUPRC on the training 80%.
The test 20% is scored once per model only after every choice is made.
Outputs: models/dropout_model_<checkpoint>.joblib, reports/results/*.json,
reports/figures/*.png.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from ml import eda, figures
from ml.config import (
    CHECKPOINTS,
    HIGH_RISK_CUTOFF,
    LOW_RISK_CUTOFF,
    POSITIVE_CLASS,
    RELIABILITY_BINS,
    RESULTS_DIR,
    artifact_path,
)
from ml.data import Dataset, features_for, load_dataset
from ml.evaluate import (
    best_f1_threshold,
    bootstrap_ci,
    calibrated,
    confusion,
    cv_scores,
    out_of_fold,
    point_metrics,
    reliability,
    tier_table,
    tune,
)
from ml.explain import global_figures, tree_explainer
from ml.models import CANDIDATES, Candidate, stacking, voting

N_ENSEMBLE_MEMBERS = 4


def _library_versions() -> dict[str, str]:
    import catboost
    import lightgbm
    import xgboost

    return {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, "catboost": catboost.__version__}


def train_checkpoint(data: Dataset, checkpoint: str, candidates: list[Candidate], quick: bool) -> dict:
    features = features_for(checkpoint, data.raw)
    X_train, X_test = data.X_train[features], data.X_test[features]
    y_train, y_test = data.y_train, data.y_test.to_numpy()
    print(f"\n{'=' * 78}\nCHECKPOINT {checkpoint}: {len(features)} features\n{'=' * 78}")

    fitted: dict[str, Any] = {}
    rows: dict[str, dict] = {}
    params: dict[str, dict] = {}
    family: dict[str, str] = {}
    for cand in candidates:
        model = cand.build(features)
        best, best_params, row = (clone(model).fit(X_train, y_train), {}, cv_scores(model, X_train, y_train)) \
            if quick else tune(model, cand.space, X_train, y_train)
        fitted[cand.name], rows[cand.name], params[cand.name], family[cand.name] = best, row, best_params, cand.family
        print(f"  {cand.name:<30} CV AUPRC {row['AUPRC']:.4f} ± {row['AUPRC_sd']:.4f}  "
              f"F1 {row['F1']:.3f}  ({row['fit_seconds']}s)")

    ranked = [n for n in sorted(rows, key=lambda n: rows[n]["AUPRC"], reverse=True) if "Dummy" not in n]
    members = [(f"m{i}", fitted[n]) for i, n in enumerate(ranked[:N_ENSEMBLE_MEMBERS])]
    if not quick:
        for name, make in (("Soft Voting Ensemble", voting), ("Stacking Ensemble", stacking)):
            model = make(members)
            row = cv_scores(model, X_train, y_train)
            fitted[name], rows[name], family[name] = clone(model).fit(X_train, y_train), row, "Meta ensemble"
            params[name] = {"members": ranked[:N_ENSEMBLE_MEMBERS]}
            print(f"  {name:<30} CV AUPRC {row['AUPRC']:.4f} ± {row['AUPRC_sd']:.4f}  ({row['fit_seconds']}s)")

    table = pd.DataFrame(rows).T
    winner = str(table["AUPRC"].idxmax())
    runner_up = str(table.drop(index=winner)["AUPRC"].idxmax())
    gap_sd = (table.loc[winner, "AUPRC"] - table.loc[runner_up, "AUPRC"]) / max(table.loc[winner, "AUPRC_sd"], 1e-9)
    print(f"\nSelected: {winner} (lead over {runner_up}: {gap_sd:.2f} fold-SDs)")

    # Informational only: every model on the test set at 0.5. Never used for selection.
    test_probabilities = {n: m.predict_proba(X_test)[:, 1] for n, m in fitted.items()}
    for name, p in test_probabilities.items():
        rows[name]["test_AUPRC"] = float(point_metrics(y_test, p, 0.5)["AUPRC"])
        rows[name]["test_F1@0.5"] = float(point_metrics(y_test, p, 0.5)["F1"])

    # Explainer: the winner if it is a single tree model, else the best tree model.
    tree_names = {c.name for c in candidates if c.tree}
    explain_name = next((n for n in [winner] + ranked if n in tree_names), None)

    # Imbalance: does re-weighting the Dropout class help? (checked on two model types)
    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    imbalance = {}
    if not quick:
        lr = next(c for c in candidates if c.name == "Logistic Regression").build(features)
        imbalance["Logistic Regression"] = {
            "none": cv_scores(lr, X_train, y_train)["AUPRC"],
            "class_weight=balanced": cv_scores(clone(lr).set_params(model__class_weight="balanced"),
                                               X_train, y_train)["AUPRC"]}
        if explain_name:
            base = fitted[explain_name]
            weight_param = {"XGBoost": {"model__scale_pos_weight": ratio},
                            "LightGBM": {"model__class_weight": "balanced"},
                            "CatBoost": {"model__auto_class_weights": "Balanced"}}.get(
                explain_name, {"model__class_weight": "balanced"})
            imbalance[explain_name] = {
                "none": rows[explain_name]["AUPRC"],
                "re-weighted": cv_scores(clone(base).set_params(**weight_param), X_train, y_train)["AUPRC"]}

    # Financial-field sensitivity: how much the best tree model leans on Debtor / Tuition fees.
    financial = {}
    if explain_name and not quick:
        cand = next(c for c in candidates if c.name == explain_name)
        slim = features_for(checkpoint, data.raw, drop_financial=True)
        tuned = {f"model__{k}": (tuple(v) if isinstance(v, list) else v) for k, v in params[explain_name].items()}
        slim_model = cand.build(slim).set_params(**tuned)
        financial = {"with": rows[explain_name]["AUPRC"],
                     "without": cv_scores(slim_model, data.X_train[slim], y_train)["AUPRC"],
                     "model": explain_name}

    # Calibrate + threshold on out-of-fold training predictions.
    chosen = fitted[winner]
    oof_raw = out_of_fold(clone(chosen), X_train, y_train)
    oof_cal = out_of_fold(calibrated(chosen), X_train, y_train)
    threshold = best_f1_threshold(y_train.to_numpy(), oof_cal)
    calibration = {
        "uncalibrated": {k: point_metrics(y_train.to_numpy(), oof_raw, 0.5)[k] for k in ("AUPRC", "ROC_AUC", "Brier")},
        "isotonic": {k: point_metrics(y_train.to_numpy(), oof_cal, 0.5)[k] for k in ("AUPRC", "ROC_AUC", "Brier")},
    }
    oof_metrics = point_metrics(y_train.to_numpy(), oof_cal, threshold)
    print(f"Threshold {threshold:.3f} | OOF precision {oof_metrics['Precision']:.3f} "
          f"recall {oof_metrics['Recall']:.3f} F1 {oof_metrics['F1']:.3f}")

    final = calibrated(chosen).fit(X_train, y_train)
    p_test = final.predict_proba(X_test)[:, 1]
    test = {"metrics": {k: round(float(v), 4) for k, v in point_metrics(y_test, p_test, threshold).items()},
            "ci": bootstrap_ci(y_test, p_test, threshold),
            "confusion": confusion(y_test, p_test, threshold),
            "reliability": reliability(y_test, p_test, RELIABILITY_BINS),
            "reliability_uncalibrated": reliability(y_test, chosen.predict_proba(X_test)[:, 1], RELIABILITY_BINS),
            "tiers": tier_table(p_test, y_test)}
    p_enrolled = final.predict_proba(data.unlabeled[features])[:, 1]
    print(f"Test: {test['metrics']}  confusion {test['confusion']}")

    shap_top = {}
    explain_model = fitted[explain_name] if explain_name else None
    if explain_model is not None:
        try:
            shap_top = global_figures(tree_explainer(explain_model), X_test, checkpoint, explain_name)
        except Exception as error:  # noqa: BLE001 - SHAP is best-effort
            print(f"SHAP skipped: {error!r}")

    # Figures.
    figures.model_comparison(table, checkpoint, winner)
    figures.metric_heatmap(table, checkpoint)
    top_for_curves = [winner] + [n for n in ranked if n != winner][:4] + ["Dummy (baseline)"]
    curve_p = {f"{winner} (calibrated)": p_test}
    curve_p.update({n: test_probabilities[n] for n in top_for_curves[1:] if n in test_probabilities})
    figures.curves(y_test, curve_p, checkpoint)
    figures.confusion_matrix(test["confusion"], checkpoint, threshold)
    figures.reliability(test["reliability_uncalibrated"], test["reliability"], checkpoint)
    figures.threshold_curve(y_train.to_numpy(), oof_cal, threshold, checkpoint)
    figures.tier_chart(test["tiers"], tier_table(p_enrolled), checkpoint)

    joblib.dump({
        "model": final,
        "explain_model": explain_model,
        "explain_model_name": explain_name,
        "model_name": winner,
        "checkpoint": checkpoint,
        "features": features,
        "threshold": threshold,
        "tier_cutoffs": {"low": LOW_RISK_CUTOFF, "high": HIGH_RISK_CUTOFF},
        "positive_class": POSITIVE_CLASS,
        "classes": ["Graduate", "Dropout"],
        "versions": _library_versions(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
    }, artifact_path(checkpoint), compress=3)
    print(f"Saved {artifact_path(checkpoint)}")

    return {
        "features": features,
        "selected": winner,
        "runner_up": runner_up,
        "lead_in_fold_sd": round(float(gap_sd), 2),
        "explain_model": explain_name,
        "threshold": round(threshold, 4),
        "cv_table": {n: {k: round(float(v), 4) for k, v in r.items()} for n, r in rows.items()},
        "family": family,
        "best_params": params,
        "imbalance": imbalance,
        "financial_sensitivity": financial,
        "calibration_oof": {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in calibration.items()},
        "oof_at_threshold": {k: round(float(v), 4) for k, v in oof_metrics.items()},
        "test": test,
        "enrolled_tiers": tier_table(p_enrolled),
        "shap_top": shap_top,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="3 models, no tuning (smoke test)")
    args = parser.parse_args()

    start = time.perf_counter()
    eda_summary = eda.run()
    data = load_dataset()
    print(f"Split: {data.audit['train_rows']} train / {data.audit['test_rows']} test "
          f"(dropout rate {data.audit['test_dropout_rate']:.3f})")
    candidates = CANDIDATES
    if args.quick:
        keep = {"Dummy (baseline)", "Logistic Regression", "XGBoost"}
        candidates = [c for c in CANDIDATES if c.name in keep]

    results = {cp: train_checkpoint(data, cp, candidates, args.quick) for cp in CHECKPOINTS}
    figures.checkpoint_comparison(results)

    summary = {"data": data.audit, "eda": eda_summary, "checkpoints": results,
               "versions": _library_versions(), "runtime_minutes": round((time.perf_counter() - start) / 60, 1)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / ("training_results_quick.json" if args.quick else "training_results.json")
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nDone in {summary['runtime_minutes']} min. Results: {out}")


if __name__ == "__main__":
    main()
