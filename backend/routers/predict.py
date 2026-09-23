"""POST /predict - model + SHAP inference.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from fastapi import APIRouter

from config import DECISION_THRESHOLD
from schemas import PredictResponse, ShapFactorOut, StudentFeatures
from services.model import FEATURE_NAMES
from services.predictor import predict_student

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
async def predict(features: StudentFeatures) -> PredictResponse:
    """Return risk score + SHAP factors for one student."""
    result = predict_student(features)
    raw_values = list(features.model_dump().values())
    value_by_feature = dict(zip(FEATURE_NAMES, raw_values))

    return PredictResponse(
        risk_score=result.dropout_probability,
        risk_class=result.risk_level,
        threshold=DECISION_THRESHOLD,
        shap_factors=[
            ShapFactorOut(
                feature=factor["factor"],
                value=float(value_by_feature.get(factor["factor"], 0.0)),
                shap_value=float(factor["impact"]),
                direction=factor["direction"],
            )
            for factor in result.top_factors
        ],
    )
