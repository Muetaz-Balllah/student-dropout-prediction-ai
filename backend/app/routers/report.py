"""POST /report - prediction + LLM advisory report.

Owner: Mohammed Hamzah / Muetaz Qambar
"""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas import ReportResponse, StudentFeatures
from backend.app.services.llm import build_report

router = APIRouter(tags=["report"])


@router.post("/report", response_model=ReportResponse)
async def report(features: StudentFeatures) -> ReportResponse:
    """Return risk factors + an LLM-generated advisory report."""
    raise NotImplementedError("TODO: implement after /predict and llm client land")