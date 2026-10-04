"""End-to-end API checks against the committed model artifact.

Owner: Mohamed Abuain (Integration & QA)
"""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml.config import RAW_DATASET, artifact_path

pytestmark = pytest.mark.skipif(not artifact_path("sem2").exists(),
                                reason="run `python -m ml.train` first")


@pytest.fixture(scope="module")
def client():
    from main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def students():
    return pd.read_csv(RAW_DATASET)


def payload(row: pd.Series) -> dict:
    from schemas import StudentFeatures

    names = list(StudentFeatures.model_fields)
    values = row.drop(labels="target").tolist()
    return {name: (float(v) if isinstance(v, float) else int(v)) for name, v in zip(names, values)}


def test_health_reports_model_ready(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_failing_student_scores_higher_than_graduate(client, students):
    dropout = students[(students.target == "Dropout") & (students["Curricular units 2nd sem (approved)"] == 0)].iloc[0]
    graduate = students[(students.target == "Graduate") & (students["Curricular units 2nd sem (approved)"] >= 6)].iloc[0]
    high = client.post("/dropout-prediction/predict", json=payload(dropout)).json()
    low = client.post("/dropout-prediction/predict", json=payload(graduate)).json()
    assert high["dropout_probability"] > 0.7 > low["dropout_probability"]
    assert high["risk_level"] == "مرتفع"
    assert set(high["probabilities"]) == {"Graduate", "Dropout"}


def test_prediction_explains_top_three_factors(client, students):
    body = client.post("/dropout-prediction/predict", json=payload(students.iloc[0])).json()
    assert len(body["top_factors"]) == 3
    assert all(not f["approximate"] for f in body["top_factors"])


def test_predict_returns_trained_threshold(client, students):
    body = client.post("/predict", json=payload(students.iloc[0])).json()
    assert 0.05 < body["threshold"] < 0.95
    assert len(body["shap_factors"]) == 3


def test_missing_field_is_rejected(client, students):
    body = payload(students.iloc[0])
    body.pop("GDP")
    assert client.post("/dropout-prediction/predict", json=body).status_code == 422


def test_batch_upload_scores_every_row(client, students):
    csv = students.drop(columns="target").head(25).to_csv(index=False).encode()
    body = client.post("/dropout-prediction/predict-batch", files={"file": ("s.csv", csv, "text/csv")}).json()
    assert body["total_students"] == 25


SEM2_FIELDS = (
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
)


def test_sem1_checkpoint_scores_without_second_semester_fields(client, students):
    if not artifact_path("sem1").exists():
        pytest.skip("sem1 artifact missing")
    body = payload(students.iloc[0])
    scored = client.post("/dropout-prediction/predict?checkpoint=sem1", json=body)
    assert scored.status_code == 200
    assert 0 <= scored.json()["dropout_probability"] <= 1
    assert len(scored.json()["top_factors"]) == 3
    assert all("2nd sem" not in factor["factor"] for factor in scored.json()["top_factors"])

    for key in SEM2_FIELDS:
        body.pop(key)
    early = client.post("/dropout-prediction/predict?checkpoint=sem1", json=body)
    assert early.status_code == 200
    late = client.post("/dropout-prediction/predict", json=body)
    assert late.status_code == 400


def test_sem1_batch_ignores_missing_second_semester_columns(client, students):
    if not artifact_path("sem1").exists():
        pytest.skip("sem1 artifact missing")
    frame = students.drop(columns="target").head(5)
    frame = frame.loc[:, [column for column in frame.columns if "2nd sem" not in column]]
    csv = frame.to_csv(index=False).encode()
    files = {"file": ("s.csv", csv, "text/csv")}
    body = client.post("/dropout-prediction/predict-batch?checkpoint=sem1", files=files).json()
    assert body["total_students"] == 5
    rejected = client.post("/dropout-prediction/predict-batch", files=files)
    assert rejected.status_code == 400


def test_report_falls_back_without_llm_key(client, students, monkeypatch):
    monkeypatch.setattr("llm.client.config.GROQ_API_KEY", "")
    monkeypatch.setattr("llm.client.config.OPENAI_API_KEY", "")
    body = client.post("/report?lang=en", json=payload(students.iloc[0])).json()
    assert body["report_text"]
    assert body["report_lang"] == "en"
