"""Dropout prediction routes.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from io import BytesIO
from typing import Literal

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from schemas import RiskPredictionResponse, StudentFeatures
from services.predictor import evaluate_batch, evaluate_dropout_risk

router = APIRouter(prefix="/dropout-prediction", tags=["Dropout Prediction"])


@router.post("/predict", response_model=RiskPredictionResponse)
def predict(
    student: StudentFeatures,
    checkpoint: Literal["sem1", "sem2"] = Query(default="sem2"),
):
    """Score one student. ``checkpoint=sem1`` uses the end-of-1st-semester model."""
    return evaluate_dropout_risk(student, checkpoint)


@router.post("/predict-batch")
async def predict_batch_endpoint(
    file: UploadFile = File(...),
    checkpoint: Literal["sem1", "sem2"] = Query(default="sem2"),
):
    filename = file.filename or ""
    content = await file.read()

    if filename.endswith(".csv"):
        df = pd.read_csv(BytesIO(content))
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(BytesIO(content))
    else:
        raise HTTPException(status_code=400, detail="الملف يجب أن يكون CSV أو Excel")

    return evaluate_batch(df, checkpoint)
