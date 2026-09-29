# Setup Guide

## Prerequisites

- Python 3.10+
- Git
- Dataset: `students_dropout_academic_success.csv` (public Academic Dropout dataset)

## 1. Clone & Environment

```bash
# Clone (already done locally)
git clone git@github.com:Abdulqadir-Aldhalia/sic_maven.git
cd sic_maven

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r backend/requirements.txt
```

## 2. The Data

The UCI dataset is already committed at `data/raw/students_dropout_academic_success.csv`
(public, CC BY 4.0). See `data/README.md`.

## 3. Train the Models (optional)

The two deployed models are committed in `models/`, so this step is only needed to reproduce them.

```bash
python -m ml.train          # full run, ~80 min: EDA, 18 candidates x 2 checkpoints
python -m ml.train --quick  # 1-minute smoke test (3 models, no tuning)
```

This writes `models/dropout_model_sem1.joblib` / `dropout_model_sem2.joblib`,
`reports/results/training_results.json` and every figure in `reports/figures/`.

## 4. Run the API

```bash
cd backend
uvicorn main:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

## 5. LLM Integration (optional, Week 2)

Set one of these in the environment:

```bash
export GROQ_API_KEY="..."       # or OPENAI_API_KEY
export LLM_PROVIDER="groq"      # groq | openai | ollama
export LLM_MODEL="llama-3.3-70b-versatile"  # or your choice
```

Ollama: run `ollama serve` locally and set `LLM_PROVIDER=ollama`.

## Conventions

- Black-style formatting, type hints on public functions.
- No secrets committed — use `.env` (gitignored) or environment variables.
- Each module has a `TODO` docstring marking owner + task (linked in action plan).