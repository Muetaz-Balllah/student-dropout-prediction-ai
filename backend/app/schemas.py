"""Pydantic request/response schemas.

Owner: Mohammed Hamzah (Data Validation)
TODO: map every model feature to a field; validate ranges; document in OpenAPI.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class StudentFeatures(BaseModel):
    """One student's features for the model.

    TODO: fill with the real feature set (must match ml.config.FEATURES).
    """

    sample_feature: float = Field(0.0, description="Replace with real feature")


class ShapFactorOut(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class PredictResponse(BaseModel):
    risk_score: float
    risk_class: str
    threshold: float
    shap_factors: list[ShapFactorOut]


class ReportResponse(PredictResponse):
    report_text: str
    report_lang: str = "ar"
    llm_model: str


class HealthResponse(BaseModel):
    status: str = "ok"
    model_id: str | None = None
    version: str = "0.1.0"