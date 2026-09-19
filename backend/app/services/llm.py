"""LLM reporting service.

Owner: Muetaz Qambar (assist) / Hamzah (wiring)
TODO: build the report from a Prediction + llm.build_report(); handle timeouts.
"""
from __future__ import annotations

from backend.app.schemas import ReportResponse
from llm.client import generate_report


async def build_report(prediction, llm_meta) -> ReportResponse:
    """Generate advisory report text from a Prediction.

    TODO: constrain to SHAP factors + approved actions (see docs/architecture.md).
    """
    report_text = await generate_report(prediction)
    return ReportResponse(
        risk_score=prediction.risk_score,
        risk_class=prediction.risk_class,
        threshold=prediction.threshold,
        shap_factors=[f.__dict__ for f in prediction.shap_factors],
        report_text=report_text,
        llm_model=llm_meta.get("model", "unknown"),
    )