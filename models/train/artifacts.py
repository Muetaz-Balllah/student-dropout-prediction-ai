"""Save one deployable file per checkpoint and reload it for the self-test."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from config import HIGH_RISK_CUTOFF, LOW_RISK_CUTOFF
from evaluate import assign_risk_tier


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")


def standardize_columns(frame: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Map underscore-style names (Mothers_qualification) back to CSV names."""
    canonical = {_normalize_column_name(feature): feature for feature in expected_features}
    rename_map = {
        column: canonical[_normalize_column_name(column)]
        for column in frame.columns
        if _normalize_column_name(column) in canonical
    }
    return frame.rename(columns=rename_map)


def save_model_artifact(
    path: Path,
    fitted_model: Any,
    model_name: str,
    checkpoint: str,
    threshold: float,
    features: list[str],
    library_versions: dict[str, str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": fitted_model,
            "model_name": model_name,
            "checkpoint": checkpoint,
            "threshold": threshold,
            "tier_cutoffs": {"low": LOW_RISK_CUTOFF, "high": HIGH_RISK_CUTOFF},
            "features": features,
            "positive_class": "Dropout",
            "versions": {"sklearn": sklearn.__version__, **library_versions},
        },
        path,
    )


def predict_risk_from_artifact(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Load a saved artifact and score a dataframe. Used by the loader self-test."""
    artifact = joblib.load(path)
    frame = standardize_columns(frame, artifact["features"])
    missing_columns = [feature for feature in artifact["features"] if feature not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing columns for the {artifact['checkpoint']} model: {missing_columns}")

    probabilities = artifact["model"].predict_proba(frame[artifact["features"]])[:, 1]
    result = pd.DataFrame(
        {"risk": probabilities, "flagged": probabilities >= artifact["threshold"]},
        index=frame.index,
    )
    result["tier"] = assign_risk_tier(
        probabilities, artifact["tier_cutoffs"]["low"], artifact["tier_cutoffs"]["high"]
    )
    return result
