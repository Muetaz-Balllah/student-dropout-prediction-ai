"""Train CatBoost at the sem2 and sem1 checkpoints.

Run from anywhere:

    python sic_maven/models/train/train_catboost.py
"""
from __future__ import annotations

import pandas as pd
import sklearn

from models.catboost_model import CatBoostSpec
from pipeline import train_model


def main() -> None:
    spec = CatBoostSpec()
    versions = " | ".join(f"{name} {version}" for name, version in spec.library_versions().items())
    print(f"pandas {pd.__version__} | sklearn {sklearn.__version__} | {versions}")
    train_model(spec)


if __name__ == "__main__":
    main()
