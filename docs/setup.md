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

## 2. Add the Data

```bash
mkdir -p data/raw
cp /path/to/students_dropout_academic_success.csv data/raw/
```

> `data/raw/` and `data/processed/` are gitignored. Never commit datasets.

## 3. Train the Model

```bash
python scripts/run_pipeline.py
```

This runs clean → engineer → train → evaluate → SHAP explain, writing
artifacts to `models/` (also gitignored).

## 4. Run the API

```bash
uvicorn backend.app.main:app --reload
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