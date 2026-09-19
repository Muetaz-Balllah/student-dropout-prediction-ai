"""SHAP explainability module.

Owner: Mohammed Elkharraz (main), Abdulqadir (assist, contribution logic)
TODO: Compute SHAP values (TreeExplainer), extract top-N factors per student.
TODO: Expose the SHAP output format documented for Muetaz's prompts and the API JSON.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import shap

from ml.config import EXPLAINER_ARTIFACT


@dataclass
class ShapFactor:
    feature: str
    value: float          # raw feature value for this student
    shap_value: float     # signed SHAP contribution (positive = pushes toward risk)
    direction: str        # "increases_risk" | "decreases_risk"


def build_explainer(model, X_small: np.ndarray):
    """Wrap the trained model with SHAP TreeExplainer.

    TODO: persist with joblib.dump(explainer, EXPLAINER_ARTIFACT).
    """
    explainer = shap.TreeExplainer(model)
    joblib.dump(explainer, EXPLAINER_ARTIFACT)
    return explainer


def explain_student(explainer, features: np.ndarray, feature_names, top_n: int = 3) -> list[ShapFactor]:
    """Explain one student; return the top-N drivers of risk.

    TODO: sort by |SHAP|, respect direction, cap at `top_n` negative factors.
    """
    shap_values = explainer.shap_values(features)
    # TODO: handle binary (2-class) vs one-class-per-class output shapes.
    return []