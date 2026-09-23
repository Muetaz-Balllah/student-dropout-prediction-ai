"""Model inference service.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

import pandas as pd

from config import RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD
from schemas import RiskPredictionResponse, StudentFeatures
from services.model import explain_top_factors, predict_batch, predict_probabilities


def _risk_level(prob_dropout: float) -> str:
    if prob_dropout >= RISK_HIGH_THRESHOLD:
        return "مرتفع"
    if prob_dropout >= RISK_MEDIUM_THRESHOLD:
        return "متوسط"
    return "منخفض"


def evaluate_dropout_risk(student: StudentFeatures) -> RiskPredictionResponse:
    feature_values = list(student.model_dump().values())
    probabilities = predict_probabilities(feature_values)
    prob_dropout = round(probabilities.get("Dropout", 0.0), 4)
    top_factors = explain_top_factors(feature_values, top_n=3)

    return RiskPredictionResponse(
        risk_level=_risk_level(prob_dropout),
        dropout_probability=prob_dropout,
        probabilities={k: round(v, 4) for k, v in probabilities.items()},
        top_factors=top_factors,
    )


def predict_student(features: StudentFeatures, feature_names=None) -> RiskPredictionResponse:
    """Score one student and return the Arabic risk payload."""
    return evaluate_dropout_risk(features)


def evaluate_batch(df: pd.DataFrame) -> dict:
    id_column = None
    for candidate in ["Student_ID", "student_id", "الاسم", "Name", "ID"]:
        if candidate in df.columns:
            id_column = candidate
            break

    dropout_probs = predict_batch(df)

    results = []
    for i, prob in enumerate(dropout_probs):
        prob = round(float(prob), 4)
        results.append({
            "student": str(df.iloc[i][id_column]) if id_column else f"طالب رقم {i + 1}",
            "dropout_probability": prob,
            "risk_level": _risk_level(prob),
        })

    at_risk = sorted(
        [r for r in results if r["risk_level"] in ("مرتفع", "متوسط")],
        key=lambda r: r["dropout_probability"],
        reverse=True,
    )
    safe = sorted(
        [r for r in results if r["risk_level"] == "منخفض"],
        key=lambda r: r["dropout_probability"],
        reverse=True,
    )

    return {
        "total_students": len(results),
        "at_risk_count": len(at_risk),
        "safe_count": len(safe),
        "at_risk_students": at_risk,
        "safe_students": safe,
    }
