"""Health check endpoint.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + model availability check."""
    return HealthResponse()  # TODO: report loaded model_id/version