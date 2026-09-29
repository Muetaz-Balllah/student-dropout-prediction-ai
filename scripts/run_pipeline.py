"""Run the full ML pipeline: EDA -> train every model -> evaluate -> explain -> save.

Owner: Abdulqadir (pipeline design)

Same as ``python -m ml.train``; kept so ``python scripts/run_pipeline.py`` works
from the project root as the README says.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.train import main  # noqa: E402

if __name__ == "__main__":
    main()
