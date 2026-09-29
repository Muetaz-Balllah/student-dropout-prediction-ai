"""LightGBM defaults, search space, and categorical dtype preparation."""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone

from config import RANDOM_STATE
from data import apply_categorical_dtypes, fix_categorical_dtypes
from models.base import ModelSpec


class LightGBMSpec(ModelSpec):
    name = "LightGBM"
    search_space = {
        "n_estimators": [150, 250, 400, 600],
        "num_leaves": [15, 31, 63, 127],
        "max_depth": [-1, 4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.5, 0.7, 0.9],
        "reg_lambda": [0, 1, 3, 10],
        "min_child_samples": [5, 10, 20, 40],
    }

    def prepare(
        self,
        frame: pd.DataFrame,
        categorical_columns: list[str],
        category_source: pd.DataFrame,
    ) -> pd.DataFrame:
        dtypes = fix_categorical_dtypes(category_source, categorical_columns)
        return apply_categorical_dtypes(frame, dtypes)

    def build(self, categorical_columns: list[str], **overrides: Any) -> LGBMClassifier:
        params = dict(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        params.update(overrides)
        return LGBMClassifier(**params)

    def with_class_weight(self, estimator: Any, y_train: pd.Series) -> LGBMClassifier:
        weighted = clone(estimator)
        weighted.set_params(class_weight="balanced")
        return weighted

    def clone_for_columns(self, estimator: Any, categorical_columns: list[str]) -> LGBMClassifier:
        params = {key: value for key, value in estimator.get_params().items() if key != "cat_features"}
        return LGBMClassifier(**params)

    def library_versions(self) -> dict[str, str]:
        return {"lightgbm": lgb.__version__}
