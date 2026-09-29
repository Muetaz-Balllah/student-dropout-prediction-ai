"""Central configuration for paths, features and model settings.

Owner: Abdulqadir (@Abdulqadir-Aldhalia)

Prediction points (instructor review): the model is built twice.
  * ``sem1`` - end of the 1st semester: all 2nd-semester columns are removed.
  * ``sem2`` - end of the 2nd semester: every column is available.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

RAW_DATASET = RAW_DATA_DIR / "students_dropout_academic_success.csv"
PROCESSED_DATASET = PROCESSED_DATA_DIR / "students_labeled.csv"

TARGET_COLUMN = "target"
POSITIVE_CLASS = "Dropout"   # the at-risk class (label 1)
NEGATIVE_CLASS = "Graduate"  # label 0
UNLABELED_CLASS = "Enrolled"  # outcome unknown: never trained or tested on

CHECKPOINTS = ("sem2", "sem1")
DEPLOYED_CHECKPOINT = "sem2"  # the API scores the full 36-feature form


def artifact_path(checkpoint: str) -> Path:
    return MODELS_DIR / f"dropout_model_{checkpoint}.joblib"


# Split / cross-validation.
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_CV_FOLDS = 5
N_SEARCH_ITER = 12

# Risk tiers handed to advisors. "Review" is the uncertain band for human review.
LOW_RISK_CUTOFF = 0.20
HIGH_RISK_CUTOFF = 0.80
N_BOOTSTRAP = 1000
RELIABILITY_BINS = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001]

BINARY_COLUMNS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]
# Integer codes with no order (course id, parent occupation, ...).
NOMINAL_COLUMNS = [
    "Marital Status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]
FINANCIAL_COLUMNS = ["Debtor", "Tuition fees up to date"]

# Nominal levels seen for fewer students than this are pooled by the one-hot encoder.
MIN_CATEGORY_FREQUENCY = 20
