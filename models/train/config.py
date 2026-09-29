"""Shared settings for the LightGBM and CatBoost training scripts."""
from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import StratifiedKFold

# sic_maven/models/train/config.py -> sic_maven/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "students_dropout_academic_success.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"

RANDOM_STATE = 42
CHECKPOINTS = ["sem2", "sem1"]
N_CV_FOLDS = 5
CV = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
N_SEARCH_ITER = 12

LOW_RISK_CUTOFF = 0.20
HIGH_RISK_CUTOFF = 0.80
N_BOOTSTRAP = 1000
RELIABILITY_BINS = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001]

BINARY_FLAG_COLUMNS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]
MULTI_LEVEL_CATEGORICAL_COLUMNS = [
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
ALL_CATEGORICAL_COLUMNS = BINARY_FLAG_COLUMNS + MULTI_LEVEL_CATEGORICAL_COLUMNS

CV_SCORING = {"AUPRC": "average_precision", "ROC_AUC": "roc_auc", "Brier": "neg_brier_score"}
