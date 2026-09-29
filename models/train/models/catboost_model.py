"""CatBoost defaults, search space, and categorical column names."""
from __future__ import annotations

from typing import Any

import catboost
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone

from config import RANDOM_STATE
from models.base import ModelSpec


class CatBoostSpec(ModelSpec):
    name = "CatBoost"
    search_space = {
        "iterations": [150, 250, 400, 600],
        "depth": [4, 6, 8, 10],
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "l2_leaf_reg": [1, 3, 5, 10],
        "bagging_temperature": [0, 0.5, 1.0],
    }

    def prepare(
        self,
        frame: pd.DataFrame,
        categorical_columns: list[str],
        category_source: pd.DataFrame,
    ) -> pd.DataFrame:
        # CatBoost reads the raw values and is told which names are categorical.
        return frame

    def build(self, categorical_columns: list[str], **overrides: Any) -> CatBoostClassifier:
        # cat_features must be a tuple. sklearn clone() compares get_params(),
        # and CatBoost round-trips a tuple but not a list.
        params = dict(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_state=RANDOM_STATE,
            cat_features=tuple(categorical_columns),
            verbose=False,
            allow_writing_files=False,
        )
        params.update(overrides)
        return CatBoostClassifier(**params)

    def with_class_weight(self, estimator: Any, y_train: pd.Series) -> CatBoostClassifier:
        weighted = clone(estimator)
        weighted.set_params(auto_class_weights="Balanced")
        return weighted

    def clone_for_columns(self, estimator: Any, categorical_columns: list[str]) -> CatBoostClassifier:
        params = {key: value for key, value in estimator.get_params().items() if key != "cat_features"}
        return CatBoostClassifier(cat_features=tuple(categorical_columns), **params)

    def library_versions(self) -> dict[str, str]:
        return {"catboost": catboost.__version__}
