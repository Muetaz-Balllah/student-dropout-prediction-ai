"""LLM client (Groq / OpenAI / Ollama) with a deterministic fallback.

Owner: Muetaz Qambar (LLM Integration, Fallback Logic)
A failed or invalid model response never raises to the API. The caller receives
a report built only from the risk score, the SHAP factors, and the approved actions.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx

from llm import config
from llm.prompts import (
    APPROVED_ACTIONS,
    build_messages,
    fallback_summary,
    factor_dicts,
    render_report,
    select_fallback_actions,
)

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_BANNED = {
    "ar": ("تشخيص طبي", "مرض", "سينسحب حتمًا", "سبب مؤكد"),
    "en": ("medical diagnosis", "disease", "will definitely", "certain cause"),
}


class LLMError(Exception):
    """A provider or validation failure that should become the fallback report."""


def fallback_report(
    risk_score: float,
    risk_class: str,
    factors: list[Any],
    lang: str = config.DEFAULT_LANG,
) -> str:
    """Template used when the LLM is missing, down, or returns an invalid report."""
    lang = config.normalize_lang(lang)
    rows = factor_dicts(factors)
    actions = select_fallback_actions(risk_class, rows, lang)
    return render_report(
        lang=lang,
        risk_score=risk_score,
        risk_class=risk_class,
        factors=rows,
        summary=fallback_summary(lang),
        actions=actions,
    )


def _parse_json(raw: str) -> dict[str, Any]:
    text = _FENCE.sub("", raw.strip())
    data = json.loads(text)
    if not isinstance(data, dict):
        raise LLMError("Model response was not a JSON object.")
    return data


def _validate(raw: str, lang: str) -> tuple[str, list[str]]:
    data = _parse_json(raw)
    summary = data.get("summary")
    actions = data.get("recommended_actions")
    if not isinstance(summary, str) or not summary.strip():
        raise LLMError("Model summary was empty.")
    if len(summary) > 1500:
        raise LLMError("Model summary was too long.")
    lowered = summary.casefold()
    if any(phrase.casefold() in lowered for phrase in _BANNED[lang]):
        raise LLMError("Model summary contained a forbidden claim.")
    if not isinstance(actions, list) or not actions:
        raise LLMError("Model returned no actions.")

    allowed = set(APPROVED_ACTIONS[lang])
    cleaned: list[str] = []
    for action in actions:
        if not isinstance(action, str) or action not in allowed:
            raise LLMError("Model returned an action outside the approved list.")
        if action not in cleaned:
            cleaned.append(action)
    return summary.strip(), cleaned[:4]


def _api_key(provider: str) -> str:
    if provider == "groq":
        return config.GROQ_API_KEY
    if provider == "openai":
        return config.OPENAI_API_KEY
    return ""


def _endpoint(provider: str) -> tuple[str, dict[str, str], dict[str, Any]]:
    model = config.MODELS[provider]
    if provider == "ollama":
        base = config.OLLAMA_BASE_URL.rstrip("/")
        return (
            f"{base}/api/chat",
            {},
            {"model": model, "stream": False, "format": "json"},
        )
    headers = {"Authorization": f"Bearer {_api_key(provider)}"}
    if provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
    else:
        url = "https://api.openai.com/v1/chat/completions"
    body = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    return url, headers, body


def _message_text(provider: str, payload: dict[str, Any]) -> str:
    if provider == "ollama":
        content = payload.get("message", {}).get("content", "")
    else:
        choices = payload.get("choices") or []
        if not choices:
            raise LLMError("Provider response had no choices.")
        content = choices[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise LLMError("Provider response was empty.")
    return content


async def _post_once(provider: str, messages: list[dict[str, str]]) -> str:
    url, headers, extra = _endpoint(provider)
    body = {**extra, "messages": messages}
    async with httpx.AsyncClient(timeout=config.TIMEOUT_SECONDS) as client:
        response = await client.post(url, headers=headers, json=body)
    if response.status_code in {429, 500, 502, 503, 504}:
        raise httpx.HTTPStatusError(
            f"retryable status {response.status_code}",
            request=response.request,
            response=response,
        )
    if response.status_code >= 400:
        raise LLMError(f"Provider rejected the request ({response.status_code}).")
    return _message_text(provider, response.json())


async def _complete(provider: str, messages: list[dict[str, str]]) -> str:
    if provider not in config.MODELS:
        raise LLMError(f"Unknown LLM provider: {provider}")
    if provider in {"groq", "openai"} and not _api_key(provider):
        raise LLMError(f"Missing API key for {provider}.")

    last_error: Exception | None = None
    attempts = config.MAX_RETRIES + 1
    for attempt in range(attempts):
        try:
            return await _post_once(provider, messages)
        except LLMError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_error = exc
            logger.warning("LLM attempt %s/%s failed: %s", attempt + 1, attempts, exc)
            if attempt + 1 < attempts:
                await asyncio.sleep(0.2)
    raise LLMError(str(last_error) if last_error else "LLM request failed.")


async def generate_report(
    risk_score: float,
    risk_class: str,
    factors: list[Any],
    lang: str = config.DEFAULT_LANG,
    provider: str | None = None,
) -> tuple[str, str]:
    """Return ``(report_text, model_name)``. Model name is ``fallback`` on failure."""
    lang = config.normalize_lang(lang)
    chosen = (provider or config.PROVIDER).strip().lower()
    try:
        messages = build_messages(risk_score, risk_class, factors, lang)
        raw = await _complete(chosen, messages)
        summary, actions = _validate(raw, lang)
        text = render_report(
            lang=lang,
            risk_score=risk_score,
            risk_class=risk_class,
            factors=factors,
            summary=summary,
            actions=actions,
        )
        return text, config.MODELS[chosen]
    except Exception:
        logger.warning("Using fallback advisory report.", exc_info=True)
        return fallback_report(risk_score, risk_class, factors, lang), "fallback"
