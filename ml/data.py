"""Load, audit and split the dataset.

Owner: Mohammed Elkharraz (main), Abdulqadir (prediction-point design)

The raw file has no missing values or duplicates, so "cleaning" is an audit
plus the two decisions the instructor asked for: which rows have a known
outcome, and which columns exist at each prediction point.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import (
    BINARY_COLUMNS,
    FINANCIAL_COLUMNS,
    NOMINAL_COLUMNS,
    POSITIVE_CLASS,
    RANDOM_STATE,
    RAW_DATASET,
    TARGET_COLUMN,
    TEST_SIZE,
    UNLABELED_CLASS,
)


@dataclass
class Dataset:
    """One stratified split shared by every model and both checkpoints."""

    raw: pd.DataFrame
    unlabeled: pd.DataFrame  # Enrolled students, outcome unknown
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    audit: dict


def load_raw(path=RAW_DATASET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place the CSV in data/raw/.")
    return pd.read_csv(path)


def audit(df: pd.DataFrame) -> dict:
    """Data-quality numbers quoted in the report."""
    counts = df[TARGET_COLUMN].value_counts()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1] - 1),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "binary_columns": len(BINARY_COLUMNS),
        "nominal_columns": len(NOMINAL_COLUMNS),
        "numeric_columns": int(df.shape[1] - 1 - len(BINARY_COLUMNS) - len(NOMINAL_COLUMNS)),
    }


def second_semester_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "2nd sem" in c]


def features_for(checkpoint: str, df: pd.DataFrame, drop_financial: bool = False) -> list[str]:
    """Columns available at a prediction point, in CSV order."""
    columns = [c for c in df.columns if c != TARGET_COLUMN]
    if checkpoint == "sem1":
        late = set(second_semester_columns(df))
        columns = [c for c in columns if c not in late]
    if drop_financial:
        columns = [c for c in columns if c not in FINANCIAL_COLUMNS]
    return columns


def load_dataset() -> Dataset:
    df = load_raw()
    labeled = df[df[TARGET_COLUMN] != UNLABELED_CLASS]
    unlabeled = df[df[TARGET_COLUMN] == UNLABELED_CLASS].drop(columns=TARGET_COLUMN)
    y = (labeled[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    X = labeled.drop(columns=TARGET_COLUMN)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    info = audit(df)
    info.update({
        "labeled_rows": int(len(labeled)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_dropout_rate": round(float(y_train.mean()), 4),
        "test_dropout_rate": round(float(y_test.mean()), 4),
        "test_dropouts": int(y_test.sum()),
    })
    return Dataset(df, unlabeled, X_train, X_test, y_train, y_test, info)
