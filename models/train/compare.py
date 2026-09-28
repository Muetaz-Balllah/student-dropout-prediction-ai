"""Train LightGBM and CatBoost on the same split and print both comparisons.

Run from anywhere:

    python sic_maven/models/train/compare.py
"""
from __future__ import annotations

import pandas as pd

from models.catboost_model import CatBoostSpec
from models.lightgbm_model import LightGBMSpec
from data import load_training_data
from pipeline import CheckpointResult, print_final_comparison, print_known_limitations, run_checkpoint
from config import CHECKPOINTS


def main() -> None:
    data = load_training_data()
    by_model: dict[str, dict[str, CheckpointResult]] = {}
    for spec in (LightGBMSpec(), CatBoostSpec()):
        results = {checkpoint: run_checkpoint(spec, data, checkpoint) for checkpoint in CHECKPOINTS}
        print_final_comparison(results)
        by_model[spec.name] = results

    print(f"\n{'=' * 80}\nLIGHTGBM VS CATBOOST\n{'=' * 80}")
    rows = {}
    for model_name, results in by_model.items():
        for checkpoint, result in results.items():
            rows[f"{model_name} {checkpoint}"] = {
                "CV AUPRC": round(result.tuned_scores.loc[model_name, "AUPRC"], 4),
                "test AUPRC": result.test_results.loc["AUPRC", "test"],
                "threshold": round(result.threshold, 3),
            }
    print(pd.DataFrame(rows).T)
    print_known_limitations()


if __name__ == "__main__":
    main()
