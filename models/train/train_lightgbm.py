"""Train LightGBM at the sem2 and sem1 checkpoints.

Run from anywhere:

    python sic_maven/models/train/train_lightgbm.py
"""
from __future__ import annotations

import pandas as pd
import sklearn

from models.lightgbm_model import LightGBMSpec
from pipeline import train_model


def main() -> None:
    spec = LightGBMSpec()
    versions = " | ".join(f"{name} {version}" for name, version in spec.library_versions().items())
    print(f"pandas {pd.__version__} | sklearn {sklearn.__version__} | {versions}")
    train_model(spec)


if __name__ == "__main__":
    main()
