"""Inference wrapper shared by the FastAPI service.

Owner: Mohammed Hamzah (ML Integration in backend) / Elkharraz (model prep)
TODO: Implement load() + predict(), returning risk score, class and SHAP factors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import joblib

from ml.config import DECISION_THRESHOLD, EXPLAINER_ARTIFACT, MODEL_ARTIFACT, PREPROCESSOR_ARTIFACT
from ml.explain import ShapFactor


@dataclass
class Prediction:
    risk_score: float        # calibrated probability of dropout/failure
    risk_class: str          # e.g. "at_risk" | "low_risk" (threshold-dependent)
    threshold: float
    shap_factors: list[ShapFactor]


def load_model():
    """Load model + preprocessor from disk; called once at API startup."""
    model = joblib.load(MODEL_ARTIFACT)
    preprocessor = joblib.load(PREPROCESSOR_ARTIFACT)
    explainer = joblib.load(EXPLAINER_ARTIFACT)
    return model, preprocessor, explainer


def predict(
    features_processed: np.ndarray,
    feature_names: list[str],
    model,
    explainer,
    threshold: float = DECISION_THRESHOLD,
) -> Prediction:
    """Return a Prediction for one student row.

    TODO: implement calibration, thresholding and top-N SHAP extraction.
    """
    raise NotImplementedError