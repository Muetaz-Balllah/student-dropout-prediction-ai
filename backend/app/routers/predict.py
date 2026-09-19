"""POST /predict - model + SHAP inference.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas import PredictResponse, StudentFeatures
from backend.app.services.predictor import predict_student

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
async def predict(features: StudentFeatures) -> PredictResponse:
    """Return risk score + SHAP factors for one student.

    TODO: transform `features` to model feature vector; map Prediction to response.
    """
    prediction = predict_student(features, feature_names=None)
    return PredictResponse(
        risk_score=prediction.risk_score,
        risk_class=prediction.risk_class,
        threshold=prediction.threshold,
        shap_factors=[f.__dict__ for f in prediction.shap_factors],
    )