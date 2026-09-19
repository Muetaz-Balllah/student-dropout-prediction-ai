# sic_maven

**Team Maven — SIC AI Capstone Project**

## Early Student Dropout Prediction

An end-to-end AI system that predicts student dropout risk from academic and
socio-economic tabular data, explains *why* a student is at risk with SHAP,
and generates personalized, actionable advisory reports via an LLM — served
through a FastAPI backend and a user-facing frontend.

## Team

| Role | Member |
| --- | --- |
| Team Lead & System Architect | **Abdulqadir Aldhalia** |
| ML / Data Science Engineer | Mohammed Elkharraz |
| Backend Developer | Mohammed Hamzah |
| Frontend Developer | Ibraheem Darbouk |
| LLM Integration Specialist | Muetaz Qambar |
| Integration & QA Engineer | Mohammed Abuain |

## Tech Stack

- **Data / EDA:** Python, Pandas, NumPy, Matplotlib/Seaborn
- **ML:** Scikit-Learn (Random Forest), XGBoost, optional TensorFlow/Keras NN
- **Explainability (XAI):** SHAP (`TreeExplainer`)
- **Generative AI:** OpenAI / Groq API or local Ollama
- **API:** FastAPI + Uvicorn + Pydantic
- **Frontend:** TBD (Web or Flutter — decided during Week 1)
- **Testing:** pytest, E2E integration

## Repository Layout

```
sic_maven/
├── data/          # raw + processed datasets (gitignored)
├── docs/          # action plan, architecture, setup guide
├── ml/            # data cleaning, EDA, feature engineering, training, evaluation, SHAP
├── backend/       # FastAPI app: routers, schemas, services
├── llm/           # prompt templates + LLM client (Groq/OpenAI/Ollama)
├── frontend/      # placeholder — Web or Flutter (TBD)
├── models/        # trained artifacts (gitignored)
├── notebooks/     # exploratory notebooks
├── scripts/       # pipeline entry points / one-off scripts
└── tests/         # pytest suite
```

## Quick Start

> Full setup steps in [docs/setup.md](docs/setup.md).

```bash
# 1. Create env
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Place the dataset
cp students_dropout_academic_success.csv data/raw/

# 3. Train + evaluate + explain
python scripts/run_pipeline.py

# 4. Run API
uvicorn backend.app.main:app --reload
```

## Project Status

Stage 0 — initial scaffolding. See the [Action Plan](docs/action_plan.md)
for the week-by-week schedule.