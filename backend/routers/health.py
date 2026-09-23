"""Health check endpoint.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from fastapi import APIRouter

from config import ENCODER_ARTIFACT, MODEL_ARTIFACT, MODEL_FILENAME
from schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + model artifact availability."""
    ready = MODEL_ARTIFACT.is_file() and ENCODER_ARTIFACT.is_file()
    return HealthResponse(
        status="ok" if ready else "degraded",
        model_id=MODEL_FILENAME if ready else None,
    )
