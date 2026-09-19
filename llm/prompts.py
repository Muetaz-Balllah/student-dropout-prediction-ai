"""Prompt templates.

Owner: Muetaz Qambar (Prompt Engineering)
IMPORTANT (instructor): output must be constrained to SHAP factors + approved
support actions. Forbid causal/diagnostic claims. Keep JSON-structured output.
"""
from __future__ import annotations

import json

from ml.explain import ShapFactor


def build_diagnosis_prompt(risk_score: float, factors: list[ShapFactor], lang: str = "ar") -> str:
    """System prompt for the diagnostic/advisory report.

    TODO: write the full template with:
      - approved intervention/action list (team-defined),
      - explicit instruction: no medical/causal claims,
      - Arabic RTL + JSON schema for {summary, factors[], recommended_actions[]}.
    """
    factors_json = json.dumps([f.__dict__ for f in factors], ensure_ascii=False)
    return (
        "You are an academic-advisor decision support assistant for the Maven "
        f"dropout-prediction system.\nRisk score: {risk_score:.3f}\n"
        f"SHAP factors: {factors_json}\nLanguage: {lang}\n"
        "Return structured JSON only, referencing these factors and approved "
        "support actions."
    )


def build_action_plan_prompt(*args, **kwargs) -> str:
    """TODO: second template for the intervention action plan."""
    raise NotImplementedError