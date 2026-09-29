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
# Written by `python -m ml.train`: the end-of-2nd-semester model, which matches
# the 36-field form the frontend sends.
MODEL_FILENAME = "dropout_model_sem2.joblib"
MODEL_ARTIFACT = ARTIFACTS_DIR / MODEL_FILENAME

# Arabic risk bands shown in the UI. The model's own decision threshold
# (tuned during training) is stored in the artifact, see services.model.
RISK_HIGH_THRESHOLD = 0.70
RISK_MEDIUM_THRESHOLD = 0.40
