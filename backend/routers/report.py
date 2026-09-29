"""POST /report - prediction + LLM advisory report.

Owner: Mohammed Hamzah / Muetaz Qambar
"""
from __future__ import annotations

from fastapi import APIRouter, Query

from schemas import ReportResponse, ShapFactorOut, StudentFeatures
from services.llm import build_report
from services.model import FEATURE_NAMES
from services.predictor import predict_student

router = APIRouter(tags=["report"])


def _factors(features: StudentFeatures, top_factors: list) -> list[ShapFactorOut]:
    raw_values = list(features.model_dump().values())
    value_by_feature = dict(zip(FEATURE_NAMES, raw_values))
    return [
        ShapFactorOut(
            feature=factor["factor"],
            value=float(value_by_feature.get(factor["factor"], 0.0)),
            shap_value=float(factor["impact"]),
            direction=factor["direction"],
        )
        for factor in top_factors
    ]


@router.post("/report", response_model=ReportResponse)
async def report(
    features: StudentFeatures,
    lang: str = Query(default="ar", pattern="^(ar|en)$"),
) -> ReportResponse:
    """Return risk factors and an advisory report in Arabic (``ar``) or English (``en``)."""
    result = predict_student(features)
    factors = _factors(features, result.top_factors)
    return await build_report(result, factors, lang=lang)
