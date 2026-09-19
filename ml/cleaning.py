"""Data cleaning module.

Owner: Mohammed Elkharraz (main)
TODO: Load CSV, handle missing values, remove duplicates, fix data types.
TODO: Document the prediction point and drop features unavailable at it.
"""
from __future__ import annotations

import pandas as pd

from ml.config import RAW_DATASET


def load_raw(path: str = RAW_DATASET) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe and return a ready-to-engineer copy.

    Steps to implement:
    - drop fully-empty rows/columns,
    - impute or drop missing values (report counts),
    - drop duplicate rows,
    - fix data types (categorical vs numeric),
    - filter to the agreed prediction point.
    """
    df = df.copy()
    # TODO: implement cleaning steps.
    return df