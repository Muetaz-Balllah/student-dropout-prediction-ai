"""LLM client (Groq / OpenAI / Ollama) with fallback.

Owner: Muetaz Qambar (LLM Integration, Fallback Logic)
TODO: implement the API calls per provider; add retries, rate-limit handling,
      and a deterministic fallback (template-based report) when the LLM fails.
"""
from __future__ import annotations

from llm import config
from llm.prompts import build_diagnosis_prompt


async def generate_report(
    prediction,
    lang: str = config.DEFAULT_LANG,
    provider: str = config.PROVIDER,
) -> str:
    """Generate an advisory report for a Prediction.

    TODO: route by provider, parse/validate response, honor MAX_RETRIES/TIMEOUT.
    Steps:
      1. prompt = build_diagnosis_prompt(prediction.risk_score, prediction.shap_factors, lang)
      2. call provider (httpx/openai client)
      3. parse + validate JSON (no unapproved claims)
      4. on failure -> fallback_report() and log.
    """
    raise NotImplementedError(
        "TODO: implement per-provider calls in llm/client.py (Muetaz). "
        "Design decided - see docs/architecture.md."
    )


def fallback_report(prediction, lang: str = config.DEFAULT_LANG) -> str:
    """Deterministic template used when the LLM is unavailable.

    TODO: implement (never fabricate); output from SHAP factors only.
    """
    raise NotImplementedError