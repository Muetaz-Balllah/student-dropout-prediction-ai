"""Load the dropout dataset and build the shared train/test split."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config import ALL_CATEGORICAL_COLUMNS, DATA_PATH, RANDOM_STATE


@dataclass
class TrainingData:
    """One stratified split, reused by every model and both checkpoints."""

    df: pd.DataFrame
    unlabeled: pd.DataFrame
    X_train_full: pd.DataFrame
    X_test_full: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    second_sem_columns: list[str]


def load_and_audit_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and print a short data-quality summary."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Place students_dropout_academic_success.csv in data/raw/."
        )
    df = pd.read_csv(path)
    n_nulls = int(df.isna().sum().sum())
    n_duplicates = int(df.duplicated().sum())
    print(f"Loaded {path}")
    print(f"  shape: {df.shape} | missing values: {n_nulls} | duplicate rows: {n_duplicates}")

    class_counts = df["target"].value_counts()
    class_shares = (100 * class_counts / len(df)).round(1)
    print(pd.DataFrame({"count": class_counts, "share_%": class_shares}))
    return df


def split_labeled_and_unlabeled(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows with a known outcome (Dropout/Graduate) from Enrolled rows."""
    labeled = df[df["target"] != "Enrolled"].copy()
    unlabeled = df[df["target"] == "Enrolled"].drop(columns="target").copy()
    return labeled, unlabeled


def make_train_test_split(
    labeled: pd.DataFrame, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """One stratified 80/20 split, shared by every checkpoint and every model."""
    from sklearn.model_selection import train_test_split

    y = (labeled["target"] == "Dropout").astype(int)
    X = labeled.drop(columns="target")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )
    print(
        f"train={len(X_train)} (dropout rate {y_train.mean():.3f}) | "
        f"test={len(X_test)} (dropout rate {y_test.mean():.3f})"
    )
    return X_train, X_test, y_train, y_test


def get_second_semester_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if "2nd sem" in column]


def feature_list_for_checkpoint(
    df: pd.DataFrame,
    checkpoint: str,
    second_sem_columns: list[str],
    drop_financial: bool = False,
) -> list[str]:
    """Return the feature columns available at a given checkpoint."""
    columns = [column for column in df.columns if column != "target"]
    if checkpoint == "sem1":
        columns = [column for column in columns if column not in second_sem_columns]
    if drop_financial:
        columns = [column for column in columns if column not in ("Debtor", "Tuition fees up to date")]
    return columns


def categorical_columns_in(features: list[str]) -> list[str]:
    return [column for column in ALL_CATEGORICAL_COLUMNS if column in features]


def fix_categorical_dtypes(
    df: pd.DataFrame, categorical_columns: list[str]
) -> dict[str, pd.CategoricalDtype]:
    """Freeze categories from every row so a level seen only at prediction time still fits."""
    dtypes: dict[str, pd.CategoricalDtype] = {}
    for column in categorical_columns:
        if column in df.columns:
            categories = sorted(df[column].dropna().unique().tolist())
            dtypes[column] = pd.CategoricalDtype(categories=categories)
    return dtypes


def apply_categorical_dtypes(
    df: pd.DataFrame, dtypes: dict[str, pd.CategoricalDtype]
) -> pd.DataFrame:
    """Apply a frozen set of categorical dtypes (used by LightGBM)."""
    df = df.copy()
    for column, dtype in dtypes.items():
        if column in df.columns:
            df[column] = df[column].astype(dtype)
    return df


def load_training_data() -> TrainingData:
    """Audit the CSV, hold out Enrolled rows, and make the shared split."""
    df = load_and_audit_data()
    labeled, unlabeled = split_labeled_and_unlabeled(df)
    X_train, X_test, y_train, y_test = make_train_test_split(labeled)
    return TrainingData(
        df=df,
        unlabeled=unlabeled,
        X_train_full=X_train,
        X_test_full=X_test,
        y_train=y_train,
        y_test=y_test,
        second_sem_columns=get_second_semester_columns(df),
    )
