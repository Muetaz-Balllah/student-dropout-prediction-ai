"""LLM provider configuration.

Owner: Muetaz Qambar
API keys come from the environment or a gitignored .env file. Never hard-code them.
"""
from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _load_env_files() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    # Real environment variables win over the file.
    load_dotenv(_ROOT / ".env")
    load_dotenv(_ROOT / "backend" / ".env")


_load_env_files()

MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}

SUPPORTED_LANGS = ("ar", "en")

PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

DEFAULT_MODEL = MODELS.get(PROVIDER, "")
DEFAULT_LANG = "ar"
TIMEOUT_SECONDS = 30
MAX_RETRIES = 2


def normalize_lang(lang: str | None) -> str:
    """Return ``ar`` or ``en``. Anything else falls back to Arabic."""
    code = (lang or DEFAULT_LANG).strip().lower()
    return code if code in SUPPORTED_LANGS else DEFAULT_LANG
