"""Central configuration for paths, features and model settings.

Owner: Abdulqadir (@Abdulqadir-Aldhalia)
TODO: Lock the feature list after the prediction-point decision (see docs/architecture.md).
TODO: Ensure features unavailable at the chosen prediction point are excluded here.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"

RAW_DATASET = RAW_DATA_DIR / "students_dropout_academic_success.csv"
PROCESSED_DATASET = PROCESSED_DATA_DIR / "students_dropout_academic_success_clean.csv"

# Target: 0 = graduate, 1 = dropout/failure (confirm mapping in EDA).
TARGET_COLUMN = "target"

# Decided AFTER EDA + prediction-point review. Do not use placeholders blindly.
FEATURES = [
    # TODO: populate with final feature names once EDA is done.
]

# Model artifacts (gitignored).
MODEL_ARTIFACT = MODELS_DIR / "model.joblib"
PREPROCESSOR_ARTIFACT = MODELS_DIR / "preprocessor.joblib"
EXPLAINER_ARTIFACT = MODELS_DIR / "explainer.joblib"
METRICS_JSON = MODELS_DIR / "metrics.json"

# Split / imbalance handling.
TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY = True  # instructor: always stratify the held-out split

# Threshold selection: tuned on validation, not accuracy alone.
DECISION_THRESHOLD = 0.5  # TODO: replace with tuned value (AUPRC/recall-driven)