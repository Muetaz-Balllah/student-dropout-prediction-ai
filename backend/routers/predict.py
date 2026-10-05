"""POST /predict - model + SHAP inference.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query

from schemas import PredictResponse, ShapFactorOut, StudentFeatures
from services.model import FEATURE_NAMES, decision_threshold
from services.predictor import predict_student

router = APIRouter(tags=["predict"])


def _factor_value(value_by_feature: dict, feature: str) -> float:
    raw = value_by_feature.get(feature, 0.0)
    return float(0.0 if raw is None else raw)


@router.post("/predict", response_model=PredictResponse)
async def predict(
    features: StudentFeatures,
    checkpoint: Literal["sem1", "sem2"] = Query(default="sem2"),
) -> PredictResponse:
    """Return risk score + SHAP factors for one student.

    ``checkpoint=sem1`` scores the end-of-1st-semester model and does not
    require the 2nd-semester fields.
    """
    result = predict_student(features, checkpoint=checkpoint)
    raw_values = list(features.model_dump().values())
    value_by_feature = dict(zip(FEATURE_NAMES, raw_values))

    return PredictResponse(
        risk_score=result.dropout_probability,
        risk_class=result.risk_level,
        threshold=decision_threshold(checkpoint=checkpoint),
        shap_factors=[
            ShapFactorOut(
                feature=factor["factor"],
                value=_factor_value(value_by_feature, factor["factor"]),
                shap_value=float(factor["impact"]),
                direction=factor["direction"],
            )
            for factor in result.top_factors
        ],
    )
