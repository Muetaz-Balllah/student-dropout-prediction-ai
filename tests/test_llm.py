"""LLM report generation without a trained model or a live provider."""
from __future__ import annotations

import asyncio

import pytest

from llm.client import LLMError, _validate, fallback_report, generate_report
from llm.prompts import APPROVED_ACTIONS, disclaimer


FACTORS = [
    {
        "feature": "Curricular units 2nd sem (approved)",
        "value": 2,
        "shap_value": 1.2,
        "direction": "يرفع الخطر",
    },
    {
        "feature": "Tuition fees up to date",
        "value": 0,
        "shap_value": 0.4,
        "direction": "يرفع الخطر",
    },
]


def test_fallback_report_is_arabic_by_default():
    text = fallback_report(0.87, "مرتفع", FACTORS, "ar")
    assert "مستوى الخطر" in text
    assert "Curricular units 2nd sem (approved)" in text
    assert "مراجعة المرشد الأكاديمي" in text
    assert "استشارة مكتب الرسوم أو المنح" in text
    assert disclaimer("ar") in text


def test_fallback_report_in_english():
    text = fallback_report(0.42, "متوسط", FACTORS, "en")
    assert "Risk level: Medium" in text
    assert "increases risk" in text
    assert "Meet with the academic advisor" in text
    assert disclaimer("en") in text


def test_validate_rejects_an_action_outside_the_list():
    raw = '{"summary":"راجع العوامل المعروضة.","recommended_actions":["اتصل بولي الأمر فورًا"]}'
    with pytest.raises(LLMError):
        _validate(raw, "ar")


def test_validate_accepts_an_approved_english_action():
    action = APPROVED_ACTIONS["en"][0]
    summary, actions = _validate(
        '{"summary":"Review the listed factors with the advisor.","recommended_actions":["%s"]}'
        % action,
        "en",
    )
    assert actions == [action]
    assert "advisor" in summary.lower()


def test_generate_report_without_a_key_uses_the_fallback(monkeypatch):
    monkeypatch.setattr("llm.client.config.PROVIDER", "groq")
    monkeypatch.setattr("llm.client.config.GROQ_API_KEY", "")
    text, model_name = asyncio.run(
        generate_report(0.91, "مرتفع", FACTORS, lang="ar", provider="groq")
    )
    assert model_name == "fallback"
    assert disclaimer("ar") in text


def test_generate_report_uses_a_valid_provider_response(monkeypatch):
    action = APPROVED_ACTIONS["en"][0]
    raw = (
        '{"summary":"Review the listed factors with the advisor.",'
        f'"recommended_actions":["{action}"]}}'
    )

    async def fake_complete(provider, messages):
        assert provider == "groq"
        assert messages[0]["role"] == "system"
        return raw

    monkeypatch.setattr("llm.client._complete", fake_complete)
    monkeypatch.setattr("llm.client.config.MODELS", {"groq": "test-model"})
    text, model_name = asyncio.run(
        generate_report(0.5, "متوسط", FACTORS, lang="en", provider="groq")
    )
    assert model_name == "test-model"
    assert "Review the listed factors" in text
    assert action in text
    assert "Curricular units 2nd sem (approved)" in text
