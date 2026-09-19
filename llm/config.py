"""LLM provider configuration.

Owner: Muetaz Qambar
TODO: move API keys strictly to environment/.env; never commit them.
"""
from __future__ import annotations

import os

PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # groq | openai | ollama
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}

DEFAULT_MODEL = MODELS[PROVIDER]
DEFAULT_LANG = "ar"  # advisory reports in Arabic (RTL) unless requested otherwise
TIMEOUT_SECONDS = 30
MAX_RETRIES = 2