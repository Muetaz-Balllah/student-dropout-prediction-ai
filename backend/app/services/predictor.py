"""Model inference service.

Owner: Mohammed Hamzah (wrap ml/predict for the API)
TODO: load model artifacts on app startup, expose predict_student.
"""
from __future__ import annotations

from fastapi import HTTPException

import ml.predict as mn


# Populated at startup via lifespan.
_artifacts = None


def load_artifacts() -> None:
    global _artifacts
    _artifacts = mn.load_model()


def predict_student(features_processed, feature_names):
    if _artifacts is None:
        load_artifacts()
    model, preprocessor, explainer = _artifacts
    try:
        return mn.predict(features_processed, feature_names, model, explainer)
    except Exception as exc:  # noqa: BLE001 - surface as 500 for now
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc