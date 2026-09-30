# sic_maven

**Team Maven — SIC AI Capstone Project**

## Early Student Dropout Prediction

An end-to-end AI system that predicts student dropout risk from academic and
socio-economic tabular data, explains *why* a student is at risk with SHAP,
and generates a constrained advisory report via an LLM — served through a
FastAPI backend and a bilingual (English / Arabic RTL) React frontend.

## Team

| Role | Member |
| --- | --- |
| Team Lead & System Architect | **Abdulqadir Aldhalia** |
| ML / Data Science Engineer | Mohamed Elkharraz |
| Backend Developer | Mohammed Hamzah |
| Frontend Developer | Ibraheem Darbouk |
| LLM Integration Specialist | Muetaz Qambar |
| Integration & QA Engineer | Mohamed Abuain |

## Results

16 algorithms + 2 ensembles were tuned (random search, 5-fold stratified CV,
AUPRC) at two prediction points and compared with a Dummy baseline. Selection
used cross-validation only; the 726-student test set was scored once.

| | End of 2nd semester (`sem2`, 36 features) | End of 1st semester (`sem1`, 30 features) |
|---|---|---|
| Selected model | Soft Voting Ensemble (LightGBM, XGBoost, Hist GB, CatBoost) | Stacking Ensemble (CatBoost, Gradient Boosting, LightGBM, XGBoost) |
| CV AUPRC (baseline 0.392) | 0.949 | 0.933 |
| Test AUPRC (95% CI) | 0.973 (0.960–0.983) | 0.952 (0.934–0.967) |
| Test precision / recall | 0.933 / 0.884 | 0.859 / 0.877 |
| Dropouts caught / missed / false alarms | 251 / 33 / 18 | 249 / 35 / 41 |

The top models are within noise of each other (the ceiling comes from the
data). The strongest signal is the number of curricular units a student
passes. Full tables and 30+ figures: `reports/results/training_results.json`,
`reports/figures/`, and the final report in `reports/`.

## Learn the project

New to machine learning? Start with
[`notebooks/00_learn_ml_step_by_step.ipynb`](notebooks/00_learn_ml_step_by_step.ipynb), then
[`docs/CHART_GUIDE.md`](docs/CHART_GUIDE.md) (every report chart explained) and
[`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) (decisions and likely instructor questions).

## Tech Stack

- **Data / EDA:** Python, pandas, NumPy, Matplotlib
- **ML:** scikit-learn (Logistic Regression, LDA, Naive Bayes, KNN, Decision Tree, Random Forest,
  Extra Trees, AdaBoost, Gradient Boosting, Hist GB, SVM, MLP), XGBoost, LightGBM, CatBoost,
  soft-voting and stacking ensembles, isotonic calibration
- **Explainability:** SHAP `TreeExplainer`
- **Generative AI:** Groq / OpenAI API or local Ollama, JSON-validated with an approved-action list and a rule-based fallback
- **API:** FastAPI + Uvicorn + Pydantic
- **Frontend:** React + Vite (English / Arabic RTL)
- **Testing:** pytest (data rules, all candidates, end-to-end API, LLM guard-rails)

## Repository Layout

```
sic_maven/
├── data/raw/      # UCI dataset (committed, CC BY 4.0) — see data/README.md
├── ml/            # the ML pipeline: data, models, evaluate, explain, eda, figures, train
├── models/        # deployed artifacts: dropout_model_sem2.joblib (API), dropout_model_sem1.joblib
├── backend/       # FastAPI app: routers, schemas, services
├── llm/           # prompt templates + LLM client (Groq/OpenAI/Ollama) + fallback
├── frontend/      # React + Vite web app
├── notebooks/     # research notebooks (v1, v2) — see notebooks/README.md
├── reports/       # final report, figures/, results/, diagram script
├── scripts/       # run_pipeline.py (same as python -m ml.train)
├── docs/          # action plan, architecture, setup guide
└── tests/         # pytest suite
```

## Quick Start

> Full setup steps in [docs/setup.md](docs/setup.md). Python 3.13.

```bash
# 1. Create env
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

# 2. (Optional) retrain everything: EDA, 18 candidates x 2 checkpoints, figures, artifacts (~80 min)
python -m ml.train            # or: python -m ml.train --quick  (1-minute smoke test)

# 3. Run the API (uses the committed models/dropout_model_sem2.joblib)
uvicorn main:app --app-dir backend --reload

# 4. Run the web app
cd frontend && npm install && npm run dev

# 5. Tests
pytest
```

## Project Status

Complete: data pipeline, model comparison and selection, API, frontend, LLM
advisory report, tests (19 passing) and final report. See the
[Action Plan](docs/action_plan.md) and [Architecture](docs/architecture.md).
