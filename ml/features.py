"""Feature engineering module.

Owner: Mohammed Elkharraz (main), Abdulqadir (encoding strategy)
TODO: Encode categoricals, select features, train/test split, scaling.
TODO: Persist the fitted preprocessor for reuse at inference time.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.config import FEATURES, RANDOM_STATE, STRATIFY, TEST_SIZE, TARGET_COLUMN


def split(df: pd.DataFrame):
    """Stratified train/test split (instructor: never unstratified for this target)."""
    stratify = df[TARGET_COLUMN] if STRATIFY else None
    return train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
        shuffle=True,
    )


def build_preprocessor(numeric_cols, categorical_cols) -> Pipeline:
    """Return a ColumnTransformer-backed pipeline.

    TODO: implement (imputation + scaling for numeric, OneHot/ordinal for categorical).
    """
    raise NotImplementedError("TODO: build preprocessor")


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering; return dataframe aligned with ml.config.FEATURES."""
    df = df.copy()
    # TODO: implement encoding + feature selection.
    return df