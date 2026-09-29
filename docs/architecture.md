# System Architecture

## High-Level Design

```
┌───────────────┐     ┌─────────────────────────────────────────────────┐
│   Frontend    │     │                     FastAPI                      │
│ (React + Vite │────▶│  /health ── health check                        │
│  EN / AR RTL) │     │  /predict ── model + SHAP inference              │
│               │◀────│  /report  ── model + SHAP + LLM report           │
└───────────────┘     └──┬──────────────────────────────┬────────────────┘
                         │                              │
                 ┌───────▼────────┐            ┌────────▼─────────┐
                 │  best model    │            │    LLM client    │
                 │  (calibrated)  │            │ Groq/OpenAI/OLLA │
                 │   + SHAP       │            └────────┬─────────┘
                 └────────────────┘                     │
                                                 ┌──────▼───────┐
                                                 │ prompt templ.│
                                                 └──────────────┘
```

## Data Flow (inference)

1. Client submits student features (JSON) to `POST /predict` or `POST /report`.
2. Pydantic schema validates and maps inputs to model feature order.
3. `backend/services/model.py` loads `models/dropout_model_sem2.joblib` (written by
   `python -m ml.train`: calibrated model, threshold, feature list, SHAP tree model) and returns:
   - risk probability + class,
   - SHAP local explanation (top-N contributing factors).
4. `POST /report` additionally calls the LLM with a constrained prompt built
   from SHAP factors + approved intervention actions → natural-language report.
5. Response JSON rendered by the frontend (risk gauge + SHAP cards + report).

## Components & Ownership

| Component | Path | Owner | Status |
| --- | --- | --- | --- |
| Data loading, audit, split, prediction points | `ml/data.py`, `ml/config.py` | Elkharraz (Abdulqadir assist) | done |
| EDA figures + summary | `ml/eda.py` | Elkharraz / Abdulqadir | done |
| 16 candidate models + 2 ensembles | `ml/models.py` | Elkharraz, Abdulqadir, Muetaz | done |
| Training, selection, calibration, threshold | `ml/train.py`, `ml/evaluate.py` | Elkharraz / Abdulqadir | done |
| SHAP explainability | `ml/explain.py` | Elkharraz (main) | done |
| Research notebooks (v1, v2) | `notebooks/` | Elkharraz, Muetaz | done |
| FastAPI app + schemas + routes | `backend/` | Hamzah | done |
| LLM prompts + client + fallback | `llm/` | Muetaz | done |
| Frontend (React + Vite) | `frontend/` | Ibraheem | done |
| Tests / QA / docs | `tests/`, `docs/`, `reports/` | Abuain | done |

## Key Decisions (from instructor review)

1. **Prediction point** — Decide and document whether risk is predicted after
   Semester 1 or Semester 2. Remove features unavailable at that point from the
   model (e.g., features referencing later semesters must be dropped).
2. **Class imbalance** — Use `stratify` on train/test split; report AUPRC,
   recall, precision, and calibrated probabilities. Select the decision
   threshold on a validation set, not on accuracy alone.
3. **Baseline** — Always compare against a naive/baseline model (e.g.,
   majority class or logistic regression).
4. **Safety / decision support** — Outputs are advisor decision support, not
   final decisions. Protect student data. Flag high-risk or low-confidence
   predictions for human review / escalation.
5. **Constrained GenAI** — LLM output must be limited to structured SHAP
   factors and an approved list of support actions. Forbid causal/diagnostic
   claims. Validate hallucination, bias, and Arabic quality with advisors.

## API Contract (initial)

| Endpoint | Method | Body | Response |
| --- | --- | --- | --- |
| `/health` | GET | — | `{status, model_id, version}` |
| `/dropout-prediction/predict` | POST | `StudentFeatures` | `{risk_level, dropout_probability, probabilities, top_factors, note}` |
| `/dropout-prediction/predict-batch` | POST | CSV / Excel file | `{total_students, at_risk_count, safe_count, at_risk_students, safe_students}` |
| `/predict` | POST | `StudentFeatures` | `{risk_score, risk_class, shap_factors, threshold}` |
| `/report?lang=ar\|en` | POST | `StudentFeatures` | `predict + {report_text, report_lang, llm_model}` |

Full schemas live in `backend/schemas.py`.