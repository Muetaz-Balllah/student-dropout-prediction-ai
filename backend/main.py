"""FastAPI application factory.

Owner: Mohammed Hamzah (Backend Developer)
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `uvicorn main:app` from this folder, and still import sibling packages (llm, ml).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routers import dropout, health, predict, report
from services.model import FeatureValidationError, ModelLoadError


def create_app() -> FastAPI:
    app = FastAPI(
        title="Team Maven - Early Student Dropout Prediction API",
        description=(
            "Predict dropout risk, explain it with SHAP, and generate "
            "personalized advisory reports via LLM."
        ),
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(FeatureValidationError)
    async def invalid_features(_: Request, exc: FeatureValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ModelLoadError)
    async def model_unavailable(_: Request, exc: ModelLoadError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(report.router)
    app.include_router(dropout.router)

    @app.get("/")
    def home() -> dict[str, str]:
        return {"message": "API is running"}

    return app


app = create_app()
