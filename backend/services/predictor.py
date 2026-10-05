"""Model inference service.

Owner: Mohammed Hamzah
"""
from __future__ import annotations

import pandas as pd

from config import RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD
from schemas import RiskPredictionResponse, StudentFeatures
from services.model import (
    FEATURE_NAMES,
    FeatureValidationError,
    explain_top_factors,
    features_for,
    predict_batch,
    predict_probabilities,
)


def _risk_level(prob_dropout: float) -> str:
    if prob_dropout >= RISK_HIGH_THRESHOLD:
        return "مرتفع"
    if prob_dropout >= RISK_MEDIUM_THRESHOLD:
        return "متوسط"
    return "منخفض"


def student_feature_values(student: StudentFeatures, checkpoint: str = "sem2") -> list:
    """Values for one checkpoint, in that model's column order.

    The request body always follows the 36-field sem2 order. ``sem1`` drops the
    2nd-semester columns. A ``None`` in a column this checkpoint uses is rejected.
    """
    raw = list(student.model_dump().values())
    if len(raw) != len(FEATURE_NAMES):
        raise FeatureValidationError(
            f"Expected {len(FEATURE_NAMES)} student fields, got {len(raw)}."
        )
    by_name = dict(zip(FEATURE_NAMES, raw))
    names = features_for(checkpoint)
    missing = [name for name in names if by_name[name] is None]
    if missing:
        raise FeatureValidationError(
            "These features are required for this model: " + ", ".join(missing) + "."
        )
    return [by_name[name] for name in names]


def evaluate_dropout_risk(student: StudentFeatures, checkpoint: str = "sem2") -> RiskPredictionResponse:
    feature_values = student_feature_values(student, checkpoint)
    probabilities = predict_probabilities(feature_values, checkpoint=checkpoint)
    prob_dropout = round(probabilities.get("Dropout", 0.0), 4)
    top_factors = explain_top_factors(feature_values, top_n=3, checkpoint=checkpoint)

    return RiskPredictionResponse(
        risk_level=_risk_level(prob_dropout),
        dropout_probability=prob_dropout,
        probabilities={k: round(v, 4) for k, v in probabilities.items()},
        top_factors=top_factors,
    )


def predict_student(
    features: StudentFeatures,
    feature_names=None,
    *,
    checkpoint: str = "sem2",
) -> RiskPredictionResponse:
    """Score one student and return the Arabic risk payload."""
    return evaluate_dropout_risk(features, checkpoint)


def evaluate_batch(df: pd.DataFrame, checkpoint: str = "sem2") -> dict:
    id_column = None
    for candidate in ["Student_ID", "student_id", "الاسم", "Name", "ID"]:
        if candidate in df.columns:
            id_column = candidate
            break

    dropout_probs = predict_batch(df, checkpoint=checkpoint)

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
