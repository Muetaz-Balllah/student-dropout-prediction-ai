"""FastAPI application factory.

Owner: Mohammed Hamzah (Backend Developer)
TODO: wire routers (/health, /predict, /report), CORS, lifespan model loading.
"""
from __future__ import annotations

from fastapi import FastAPI

from backend.app.routers import health, predict, report


def create_app() -> FastAPI:
    app = FastAPI(
        title="Team Maven - Early Student Dropout Prediction API",
        description=(
            "Predict dropout risk, explain it with SHAP, and generate "
            "personalized advisory reports via LLM."
        ),
        version="0.1.0",
    )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(report.router)

    # TODO: CORS middleware for the frontend origin (dev: allow localhost).
    return app


app = create_app()