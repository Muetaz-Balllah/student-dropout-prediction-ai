"""Every candidate classifier the team trains, behind one interface.

Owner: Mohammed Elkharraz (main), Abdulqadir (tuning + selection),
       Muetaz Qambar (LightGBM / CatBoost specs)

Each candidate is a scikit-learn Pipeline that takes the raw CSV columns, so a
saved model needs no separate preprocessor: preprocessing is fitted inside
each cross-validation fold and can never leak validation data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.config import MIN_CATEGORY_FREQUENCY, NOMINAL_COLUMNS, RANDOM_STATE

SEED = RANDOM_STATE


def encoded(features: list[str]) -> ColumnTransformer:
    """One-hot nominal codes (rare levels pooled) and scale everything else."""
    nominal = [c for c in NOMINAL_COLUMNS if c in features]
    other = [c for c in features if c not in nominal]
    return ColumnTransformer([
        ("nominal", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=MIN_CATEGORY_FREQUENCY,
                                  sparse_output=False), nominal),
        ("scaled", StandardScaler(), other),
    ])


@dataclass
class Candidate:
    name: str
    family: str  # shown in the report's model table
    make: Callable[[list[str]], Any]  # features -> unfitted estimator
    space: dict[str, list] = field(default_factory=dict)  # keys use the "model__" prefix
    encoded: bool = False  # True when the pipeline one-hot encodes / scales
    tree: bool = False  # SHAP TreeExplainer works on the raw model step

    def build(self, features: list[str]) -> Pipeline:
        steps = [("prep", encoded(features))] if self.encoded else []
        return Pipeline(steps + [("model", self.make(features))])


def catboost(features: list[str]) -> CatBoostClassifier:
    # cat_features must be a tuple: sklearn's clone() round-trips tuples, not lists.
    return CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, random_seed=SEED,
                              cat_features=tuple(c for c in NOMINAL_COLUMNS if c in features),
                              verbose=False, allow_writing_files=False, thread_count=1)


CANDIDATES: list[Candidate] = [
    Candidate("Dummy (baseline)", "Baseline", lambda f: DummyClassifier(strategy="prior")),
    Candidate("Logistic Regression", "Linear", lambda f: LogisticRegression(max_iter=5000),
              {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10], "model__penalty": ["l2"]}, encoded=True),
    Candidate("Linear Discriminant Analysis", "Linear",
              lambda f: LinearDiscriminantAnalysis(solver="lsqr"),
              {"model__shrinkage": [None, "auto", 0.05, 0.1, 0.3, 0.5]}, encoded=True),
    Candidate("Gaussian Naive Bayes", "Probabilistic", lambda f: GaussianNB(),
              {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1]}, encoded=True),
    Candidate("K-Nearest Neighbours", "Instance-based", lambda f: KNeighborsClassifier(),
              {"model__n_neighbors": [5, 11, 21, 31, 51, 75], "model__weights": ["uniform", "distance"],
               "model__p": [1, 2]}, encoded=True),
    Candidate("Decision Tree", "Tree", lambda f: DecisionTreeClassifier(random_state=SEED),
              {"model__max_depth": [3, 4, 5, 6, 8, 10], "model__min_samples_leaf": [5, 10, 20, 40],
               "model__criterion": ["gini", "entropy"]}, tree=True),
    Candidate("Random Forest", "Bagging ensemble",
              lambda f: RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=1),
              {"model__max_depth": [None, 8, 12, 16], "model__min_samples_leaf": [1, 2, 4, 8],
               "model__max_features": ["sqrt", 0.3, 0.5]}, tree=True),
    Candidate("Extra Trees", "Bagging ensemble",
              lambda f: ExtraTreesClassifier(n_estimators=400, random_state=SEED, n_jobs=1),
              {"model__max_depth": [None, 8, 12, 16], "model__min_samples_leaf": [1, 2, 4, 8],
               "model__max_features": ["sqrt", 0.3, 0.5]}, tree=True),
    Candidate("AdaBoost", "Boosting ensemble", lambda f: AdaBoostClassifier(random_state=SEED),
              {"model__n_estimators": [100, 200, 400], "model__learning_rate": [0.03, 0.1, 0.3, 1.0]}),
    Candidate("Gradient Boosting", "Boosting ensemble",
              lambda f: GradientBoostingClassifier(random_state=SEED),
              {"model__n_estimators": [100, 200, 400], "model__learning_rate": [0.03, 0.05, 0.1],
               "model__max_depth": [2, 3, 4], "model__subsample": [0.7, 0.85, 1.0]}, tree=True),
    Candidate("Hist Gradient Boosting", "Boosting ensemble",
              lambda f: HistGradientBoostingClassifier(random_state=SEED),
              {"model__learning_rate": [0.03, 0.05, 0.1], "model__max_leaf_nodes": [15, 31, 63],
               "model__l2_regularization": [0, 1, 10], "model__max_iter": [100, 200, 400]}),
    Candidate("XGBoost", "Boosting ensemble",
              lambda f: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=SEED,
                                      n_jobs=1, eval_metric="logloss"),
              {"model__n_estimators": [200, 300, 400, 600], "model__max_depth": [3, 4, 5, 6],
               "model__learning_rate": [0.03, 0.05, 0.1], "model__subsample": [0.7, 0.85, 1.0],
               "model__colsample_bytree": [0.5, 0.7, 0.9], "model__min_child_weight": [1, 5, 10],
               "model__reg_lambda": [1, 3, 10]}, tree=True),
    Candidate("LightGBM", "Boosting ensemble",
              lambda f: LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED,
                                       n_jobs=1, verbose=-1),
              {"model__n_estimators": [150, 250, 400, 600], "model__num_leaves": [15, 31, 63],
               "model__learning_rate": [0.03, 0.05, 0.1], "model__subsample": [0.7, 0.85, 1.0],
               "model__subsample_freq": [1], "model__colsample_bytree": [0.5, 0.7, 0.9],
               "model__reg_lambda": [0, 1, 3, 10], "model__min_child_samples": [10, 20, 40]}, tree=True),
    Candidate("CatBoost", "Boosting ensemble", catboost,
              {"model__iterations": [200, 300, 500], "model__depth": [4, 6, 8],
               "model__learning_rate": [0.03, 0.05, 0.1], "model__l2_leaf_reg": [1, 3, 5, 10]}, tree=True),
    Candidate("Support Vector Machine", "Kernel",
              # Platt scaling turns SVM margins into probabilities (replaces SVC(probability=True)).
              lambda f: CalibratedClassifierCV(SVC(random_state=SEED), method="sigmoid", ensemble=False),
              {"model__estimator__C": [0.1, 0.3, 1, 3, 10],
               "model__estimator__gamma": ["scale", 0.003, 0.01, 0.03]},
              encoded=True),
    Candidate("Neural Network (MLP)", "Neural network",
              lambda f: MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
              {"model__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
               "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1], "model__learning_rate_init": [1e-3, 3e-3]},
              encoded=True),
]


def voting(members: list[tuple[str, Any]]) -> VotingClassifier:
    """Average the calibrated-ish probabilities of the strongest tuned models."""
    return VotingClassifier(members, voting="soft", n_jobs=1)


def stacking(members: list[tuple[str, Any]]) -> StackingClassifier:
    """A logistic-regression meta-model learns how much to trust each base model."""
    return StackingClassifier(members, final_estimator=LogisticRegression(max_iter=5000),
                              stack_method="predict_proba", cv=5, n_jobs=1)
