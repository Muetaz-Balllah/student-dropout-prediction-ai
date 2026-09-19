"""Model training module.

Owner: Mohammed Elkharraz (main) / Abdulqadir (tuning + selection)
TODO: Train Random Forest, XGBoost, optional Keras NN; hyperparameter tuning.
TODO: Compare against a simple baseline (instructor requirement).
TODO: Persist best model + preprocessor for the API.
"""
from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ml import config
from ml.config import MODEL_ARTIFACT, PREPROCESSOR_ARTIFACT, RANDOM_STATE


def baseline_accuracy(y: pd.Series) -> float:
    """Simple baseline (majority class) that every model must beat."""
    return y.value_counts(normalize=True).max()


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Train a Random Forest classifier.

    TODO: hyperparameter tuning (GridSearchCV / Optuna).
    """
    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def save_model(model, preprocessor) -> None:
    """Persist trained artifacts for the FastAPI service."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_ARTIFACT)
    joblib.dump(preprocessor, PREPROCESSOR_ARTIFACT)