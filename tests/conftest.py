"""Shared pytest setup.

The backend is run as `uvicorn main:app` from inside backend/, so its modules
import each other as top-level names (`from config import ...`). Putting both
the project root and backend/ on sys.path lets tests import them the same way.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
