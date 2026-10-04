"""Pydantic request/response schemas.

Owner: Mohammed Hamzah (Data Validation)
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class StudentFeatures(BaseModel):
    """One student, in the same order the sem2 dropout model was trained on.

    The six 2nd-semester fields are required for ``checkpoint=sem2`` and ignored
    for ``checkpoint=sem1``, so an early-warning request may omit them.
    """

    Marital_Status: int
    Application_mode: int
    Application_order: int
    Course: int
    Daytime_evening_attendance: int
    Previous_qualification: int
    Previous_qualification_grade: float
    Nacionality: int
    Mothers_qualification: int
    Fathers_qualification: int
    Mothers_occupation: int
    Fathers_occupation: int
    Admission_grade: float
    Displaced: int
    Educational_special_needs: int
    Debtor: int
    Tuition_fees_up_to_date: int
    Gender: int
    Scholarship_holder: int
    Age_at_enrollment: int
    International: int
    Curricular_units_1st_sem_credited: int
    Curricular_units_1st_sem_enrolled: int
    Curricular_units_1st_sem_evaluations: int
    Curricular_units_1st_sem_approved: int
    Curricular_units_1st_sem_grade: float
    Curricular_units_1st_sem_without_evaluations: int
    Curricular_units_2nd_sem_credited: int | None = None
    Curricular_units_2nd_sem_enrolled: int | None = None
    Curricular_units_2nd_sem_evaluations: int | None = None
    Curricular_units_2nd_sem_approved: int | None = None
    Curricular_units_2nd_sem_grade: float | None = None
    Curricular_units_2nd_sem_without_evaluations: int | None = None
    Unemployment_rate: float
    Inflation_rate: float
    GDP: float


class RiskPredictionResponse(BaseModel):
    risk_level: str = Field(..., description="مرتفع / متوسط / منخفض")
    dropout_probability: float
    probabilities: dict
    top_factors: list = Field(
        default_factory=list,
        description="أهم 3 عوامل أثّرت في هذا التنبؤ تحديدًا",
    )
    note: str = (
        "هذا مؤشر خطر إحصائي بناءً على النمط الأكاديمي، "
        "وليس تصنيفًا نهائيًا لحالة الطالب."
    )


class ShapFactorOut(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class PredictResponse(BaseModel):
    risk_score: float
    risk_class: str
    threshold: float
    shap_factors: list[ShapFactorOut]


class ReportResponse(PredictResponse):
    report_text: str
    report_lang: str = "ar"
    llm_model: str


class HealthResponse(BaseModel):
    status: str = "ok"
    model_id: str | None = None
    version: str = "0.1.0"
