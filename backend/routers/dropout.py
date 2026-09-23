"""Dropout prediction routes.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

from io import BytesIO

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from schemas import RiskPredictionResponse, StudentFeatures
from services.predictor import evaluate_batch, evaluate_dropout_risk

router = APIRouter(prefix="/dropout-prediction", tags=["Dropout Prediction"])


@router.post("/predict", response_model=RiskPredictionResponse)
def predict(student: StudentFeatures):
    return evaluate_dropout_risk(student)


@router.post("/predict-batch")
async def predict_batch_endpoint(file: UploadFile = File(...)):
    filename = file.filename or ""
    content = await file.read()

    if filename.endswith(".csv"):
        df = pd.read_csv(BytesIO(content))
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(BytesIO(content))
    else:
        raise HTTPException(status_code=400, detail="الملف يجب أن يكون CSV أو Excel")

    return evaluate_batch(df)
