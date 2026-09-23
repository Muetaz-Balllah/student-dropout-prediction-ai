"""Settings from environment / .env.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

import os
from pathlib import Path

# backend/config.py -> sic_maven/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Trained artifacts from the dropout-prediction service.
# Override the directory with DROPOUT_ARTIFACTS_DIR.
ARTIFACTS_DIR = Path(os.getenv("DROPOUT_ARTIFACTS_DIR", str(PROJECT_ROOT / "models")))
MODEL_FILENAME = "dropout_model.pkl"
ENCODER_FILENAME = "label_encoder.pkl"
MODEL_ARTIFACT = ARTIFACTS_DIR / MODEL_FILENAME
ENCODER_ARTIFACT = ARTIFACTS_DIR / ENCODER_FILENAME

# Arabic risk bands used by the dropout service.
RISK_HIGH_THRESHOLD = 0.70
RISK_MEDIUM_THRESHOLD = 0.40
DECISION_THRESHOLD = RISK_HIGH_THRESHOLD
