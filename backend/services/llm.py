"""LLM reporting service.

Owner: Muetaz Qambar (assist) / Hamzah (wiring)
Turns a finished prediction into ReportResponse. The language model never sees
more than the risk score and the SHAP factors already computed for that student.
"""
from __future__ import annotations

from schemas import ReportResponse
from llm.client import generate_report
from llm.config import normalize_lang
from services.model import decision_threshold


async def build_report(prediction, factors, lang: str = "ar", checkpoint: str = "sem2") -> ReportResponse:
    """Generate an Arabic or English advisory report for one prediction."""
    lang = normalize_lang(lang)
    report_text, model_name = await generate_report(
        risk_score=prediction.dropout_probability,
        risk_class=prediction.risk_level,
        factors=factors,
        lang=lang,
    )
    return ReportResponse(
        risk_score=prediction.dropout_probability,
        risk_class=prediction.risk_level,
        threshold=decision_threshold(checkpoint=checkpoint),
        shap_factors=factors,
        report_text=report_text,
        report_lang=lang,
        llm_model=model_name,
    )
