# System Architecture

## High-Level Design

```
┌───────────────┐     ┌─────────────────────────────────────────────────┐
│   Frontend    │     │                     FastAPI                      │
│   (TBD: Web   │────▶│  /health ── health check                        │
│    or Flutter)│     │  /predict ── model + SHAP inference              │
│               │◀────│  /report  ── model + SHAP + LLM report           │
└───────────────┘     └──┬──────────────────────────────┬────────────────┘
                         │                              │
                 ┌───────▼────────┐            ┌────────▼─────────┐
                 │  ml predictor  │            │    LLM client    │
                 │  (RF/XGBoost)  │            │ Groq/OpenAI/OLLA │
                 │   + SHAP       │            └────────┬─────────┘
                 └────────────────┘                     │
                                                 ┌──────▼───────┐
                                                 │ prompt templ.│
                                                 └──────────────┘
```

## Data Flow (inference)

1. Client submits student features (JSON) to `POST /predict` or `POST /report`.
2. Pydantic schema validates and maps inputs to model feature order.
3. `ml/predict` loads the trained artifact + preprocessing objects, returns:
   - risk probability + class,
   - SHAP local explanation (top-N contributing factors).
4. `POST /report` additionally calls the LLM with a constrained prompt built
   from SHAP factors + approved intervention actions → natural-language report.
5. Response JSON rendered by the frontend (risk gauge + SHAP cards + report).

## Components & Ownership

| Component | Path | Owner | Status |
| --- | --- | --- | --- |
| Data cleaning / EDA / features | `ml/` | Elkharraz (Abdulqadir assist) | scaffold |
| Model training / evaluation | `ml/train.py`, `ml/evaluate.py` | Elkharraz (Abdulqadir main) | scaffold |
| SHAP explainability | `ml/explain.py` | Elkharraz (main) | scaffold |
| FastAPI app + schemas + routes | `backend/` | Hamzah | scaffold |
| LLM prompts + client + fallback | `llm/` | Muetaz | scaffold |
| Frontend (TBD Web/Flutter) | `frontend/` | Ibraheem | placeholder |
| E2E / QA / docs | `tests/`, `docs/` | Abuain | scaffold |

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
| `/predict` | POST | `StudentFeatures` | `{risk_score, risk_class, shap_factors, threshold}` |
| `/report` | POST | `StudentFeatures` | `predict + {report_text, report_lang, model}` |

Full schemas live in `backend/app/schemas.py`.