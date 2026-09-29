"""ML artifact loading and inference for the dropout-prediction feature.

This module is the only place in the app that talks to the trained
scikit-learn artifacts. Everything above it (``service.py``, ``router.py``)
works with plain Python values and never touches joblib, sklearn or shap.

It provides three public functions, which are the feature's inference API:

* :func:`predict_probabilities` - probability per class for a single student.
* :func:`predict_batch`         - dropout probability for many students at once.
* :func:`explain_top_factors`   - which features pushed this one prediction up or down.

The artifact (``dropout_model_sem2.joblib``, written by ``python -m ml.train``)
is loaded lazily, exactly once per process, and shared by all requests. It
holds the calibrated classifier, its decision threshold, the feature list and
an uncalibrated tree model for SHAP. The directory it is read from can be
overridden with the ``DROPOUT_ARTIFACTS_DIR`` environment variable or by
passing a bundle explicitly, which is what tests should do.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The exact column names, in the exact order, that the model was trained on.
# sklearn stores this on the estimator as `feature_names_in_`, and it raises if
# the columns we pass differ in name OR order, so this list is verified against
# the estimator at load time (see `_verify_feature_contract`).
FEATURE_NAMES: list[str] = [
    "Marital Status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

# The class we report risk for. Must exist in the LabelEncoder's classes.
POSITIVE_CLASS = "Dropout"

MODEL_FILENAME = "dropout_model_sem2.joblib"
ARTIFACTS_DIR_ENV_VAR = "DROPOUT_ARTIFACTS_DIR"

# Plausible value ranges observed in the training data. These are *soft* checks:
# a value outside the range is logged as a warning, not rejected, because a
# genuinely unusual-but-real student should still get a prediction. They exist
# to make "someone sent age=9999" visible in the logs instead of silent.
SOFT_RANGES: dict[str, tuple[float, float]] = {
    "Age at enrollment": (15.0, 100.0),
    "Admission grade": (0.0, 200.0),
    "Previous qualification (grade)": (0.0, 200.0),
    "Curricular units 1st sem (grade)": (0.0, 20.0),
    "Curricular units 2nd sem (grade)": (0.0, 20.0),
}

# The only real-valued columns in the dataset; every other column is an integer
# code or count. CatBoost rejects a category code sent as 1.0, so frames are
# rebuilt with these training dtypes (see `_with_training_dtypes`).
FLOAT_FEATURES: frozenset[str] = frozenset({
    "Previous qualification (grade)",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
})

# Features the dataset encodes strictly as 0/1.
BINARY_FEATURES: frozenset[str] = frozenset({
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
})

# Arabic labels returned to the frontend. The frontend matches on the exact
# string "يخفض الخطر" to pick the green/down icon, so do not reword these.
DIRECTION_INCREASES = "يرفع الخطر"
DIRECTION_DECREASES = "يخفض الخطر"
DIRECTION_UNKNOWN = "غير محدد"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ModelLoadError(RuntimeError):
    """Raised when the model artifact is missing, unreadable or invalid.

    Separate from `FeatureValidationError` because the causes are different:
    this one means the *server* is misconfigured (HTTP 503), while a validation
    error means the *caller* sent bad data (HTTP 400).
    """


class FeatureValidationError(ValueError):
    """Raised when caller-supplied features cannot be used for a prediction."""


# ---------------------------------------------------------------------------
# The loaded artifact bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DropoutModelBundle:
    """Everything needed to make and explain a prediction, loaded once.

    Grouping these together (instead of four module-level globals) means a test
    can build a fake bundle and inject it, and there is a single object whose
    internal consistency we validate once at load time.

    Attributes:
        estimator: The calibrated classifier (a scikit-learn pipeline).
        class_labels: Human-readable class names, aligned position-by-position
            with the columns of ``estimator.predict_proba(...)``.
        dropout_index: Column index of ``POSITIVE_CLASS`` within ``class_labels``.
        explainer: A SHAP TreeExplainer, or ``None`` if SHAP is unavailable.
        explain_model: The uncalibrated tree model SHAP runs on.
        threshold: Decision threshold chosen during training.
        model_name: Which algorithm won model selection.
    """

    estimator: Any
    class_labels: list[str]
    dropout_index: int
    explainer: Any | None
    explain_model: Any | None = None
    threshold: float = 0.5
    model_name: str = "unknown"


def _resolve_artifacts_dir(artifacts_dir: str | Path | None = None) -> Path:
    """Decide where to read the model artifact from.

    Priority: explicit argument > ``DROPOUT_ARTIFACTS_DIR`` env var >
    ``config.ARTIFACTS_DIR`` (``sic_maven/models``).
    """
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    from_env = os.getenv(ARTIFACTS_DIR_ENV_VAR)
    if from_env:
        return Path(from_env)
    from config import ARTIFACTS_DIR

    return ARTIFACTS_DIR


def _load_pickle(path: Path, description: str) -> Any:
    """Load one joblib artifact, converting any failure into `ModelLoadError`.

    Without this, a missing file raises a bare ``FileNotFoundError`` and a file
    written by an incompatible library version raises something obscure from
    deep inside pickle. Both are turned into one error type with a message that
    says which file and what to do about it.
    """
    if not path.exists():
        raise ModelLoadError(
            f"{description} not found at '{path}'. "
            f"Re-run the training notebook to regenerate it, or set "
            f"{ARTIFACTS_DIR_ENV_VAR} to the directory that holds it."
        )
    if not path.is_file():
        raise ModelLoadError(f"{description} path '{path}' is not a file.")
    try:
        return joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see docstring
        raise ModelLoadError(
            f"Failed to read {description} from '{path}': {exc}. "
            f"The file may be corrupted, or saved with an incompatible "
            f"scikit-learn/joblib version."
        ) from exc


def _verify_feature_contract(estimator: Any, trained: list[str] | None = None) -> None:
    """Fail fast if FEATURE_NAMES no longer matches what the model expects.

    This is the single highest-value check in the file. If the list here drifts
    out of sync with the training code, sklearn will either raise a confusing
    error on every request or, worse, silently score the wrong columns. Checking
    once at startup turns that into one clear message at boot.
    """
    expected_count = getattr(estimator, "n_features_in_", None)
    if expected_count is not None and expected_count != len(FEATURE_NAMES):
        raise ModelLoadError(
            f"Model expects {expected_count} features but FEATURE_NAMES lists "
            f"{len(FEATURE_NAMES)}. Update FEATURE_NAMES to match the training data."
        )

    trained_names = trained if trained is not None else getattr(estimator, "feature_names_in_", None)
    if trained_names is None:
        # Model was fitted on a numpy array, so names cannot be cross-checked.
        logger.warning(
            "Model has no feature_names_in_; column order cannot be verified "
            "and is trusted to match FEATURE_NAMES."
        )
        return

    trained = list(trained_names)
    if trained != FEATURE_NAMES:
        missing = [n for n in trained if n not in FEATURE_NAMES]
        unexpected = [n for n in FEATURE_NAMES if n not in trained]
        detail = f"missing={missing}, unexpected={unexpected}" if (missing or unexpected) else "order differs"
        raise ModelLoadError(f"FEATURE_NAMES does not match the trained model ({detail}).")


def _build_explainer(explain_model: Any) -> Any | None:
    """Create the SHAP explainer, returning None instead of raising on failure.

    SHAP is an optional, fairly heavy dependency and a new release can break
    against a given sklearn version. Explanations are a nice-to-have; a failure
    here must never stop the app from serving predictions, so the caller falls
    back to global feature importances.
    """
    try:
        import shap  # imported lazily so the app still boots if shap is absent
    except ImportError:
        logger.warning("shap is not installed; explanations will use feature_importances_.")
        return None

    try:
        explainer = shap.TreeExplainer(explain_model.named_steps["model"])
    except Exception:  # noqa: BLE001
        logger.warning("Could not build SHAP explainer; falling back to feature_importances_.", exc_info=True)
        return None

    logger.info("SHAP TreeExplainer ready.")
    return explainer


def load_model_bundle(artifacts_dir: str | Path | None = None) -> DropoutModelBundle:
    """Load and validate the artifacts from disk.

    This is a plain function with no global state, so a test can call it
    directly against a fixture directory. Use :func:`get_model_bundle` in
    application code to get the shared, cached instance instead.

    Args:
        artifacts_dir: Directory holding the .joblib artifact. Defaults to the
            ``DROPOUT_ARTIFACTS_DIR`` env var, then the bundled path.

    Returns:
        A fully validated :class:`DropoutModelBundle`.

    Raises:
        ModelLoadError: If a file is missing, unreadable, or inconsistent with
            ``FEATURE_NAMES``.
    """
    directory = _resolve_artifacts_dir(artifacts_dir)
    logger.info("Loading dropout model artifacts from '%s'.", directory)

    artifact = _load_pickle(directory / MODEL_FILENAME, "Dropout model")
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ModelLoadError(
            f"'{MODEL_FILENAME}' is not a training artifact. Re-run `python -m ml.train`."
        )
    estimator = artifact["model"]

    if not hasattr(estimator, "predict_proba"):
        raise ModelLoadError(
            f"Loaded object of type {type(estimator).__name__} has no predict_proba(); "
            f"'{MODEL_FILENAME}' does not contain a usable classifier."
        )

    _verify_feature_contract(estimator, artifact.get("features"))
    # Training encodes Graduate as 0 and Dropout as 1, so predict_proba column 1 is Dropout.
    class_labels = list(artifact.get("classes", ["Graduate", POSITIVE_CLASS]))
    if POSITIVE_CLASS not in class_labels:
        raise ModelLoadError(f"Expected class '{POSITIVE_CLASS}' among model classes {class_labels}.")
    explain_model = artifact.get("explain_model")

    bundle = DropoutModelBundle(
        estimator=estimator,
        class_labels=class_labels,
        dropout_index=class_labels.index(POSITIVE_CLASS),
        explainer=_build_explainer(explain_model) if explain_model is not None else None,
        explain_model=explain_model,
        threshold=float(artifact.get("threshold", 0.5)),
        model_name=str(artifact.get("model_name", "unknown")),
    )
    logger.info(
        "Dropout model loaded: %s, %d features, classes=%s.",
        bundle.model_name,
        len(FEATURE_NAMES),
        class_labels,
    )
    return bundle


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------

_bundle: DropoutModelBundle | None = None
# FastAPI runs `def` endpoints in a thread pool, so two requests can hit a cold
# cache at the same time. The lock makes sure we deserialise the model once
# rather than once per concurrent request.
_bundle_lock = threading.Lock()


def get_model_bundle() -> DropoutModelBundle:
    """Return the shared bundle, loading it on first use (thread-safe).

    Loading is lazy rather than at import time so that a missing artifact
    surfaces as a handled error on the request (or at explicit warm-up) instead
    of crashing the whole process during ``import``.
    """
    global _bundle
    if _bundle is None:  # fast path: no lock once loaded
        with _bundle_lock:
            if _bundle is None:  # re-check: another thread may have won the race
                _bundle = load_model_bundle()
    return _bundle


def set_model_bundle(bundle: DropoutModelBundle | None) -> None:
    """Replace the shared bundle. Intended for tests and warm-up only."""
    global _bundle
    with _bundle_lock:
        _bundle = bundle


def reset_model_bundle() -> None:
    """Drop the cached bundle so the next call reloads from disk."""
    set_model_bundle(None)


def warmup() -> DropoutModelBundle:
    """Eagerly load the artifacts, e.g. from a FastAPI startup hook.

    Moves the ~1s load cost and any configuration error to boot time, so the
    first real user does not pay for it and a broken deployment fails loudly.
    """
    return get_model_bundle()


def _resolve(bundle: DropoutModelBundle | None) -> DropoutModelBundle:
    """Use the injected bundle if given, otherwise the shared one."""
    return bundle if bundle is not None else get_model_bundle()


def decision_threshold(*, bundle: DropoutModelBundle | None = None) -> float:
    """The cutoff chosen in training (max Dropout F1 on out-of-fold predictions)."""
    return _resolve(bundle).threshold


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _coerce_to_float(value: Any, feature_name: str) -> float:
    """Convert one incoming value to float, rejecting anything non-numeric.

    Booleans are allowed because the binary flags are naturally True/False in
    JSON; strings are rejected because silently parsing "12" hides a client bug.
    """
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise FeatureValidationError(
        f"Feature '{feature_name}' must be a number, got {type(value).__name__}: {value!r}."
    )


def _check_soft_ranges(values: Sequence[float]) -> None:
    """Log (do not reject) values outside the ranges seen during training.

    A tree model cannot extrapolate: an age of 9999 is simply routed down the
    same branch as the oldest student it ever saw, producing a confident-looking
    number from nonsense input. Logging makes that detectable after the fact.
    """
    for name, value in zip(FEATURE_NAMES, values):
        low, high = SOFT_RANGES.get(name, (None, None))
        if low is not None and not (low <= value <= high):
            logger.warning("Feature '%s'=%s is outside the expected range [%s, %s].", name, value, low, high)
        if name in BINARY_FEATURES and value not in (0.0, 1.0):
            logger.warning("Feature '%s'=%s is expected to be 0 or 1.", name, value)


def validate_feature_values(feature_values: Sequence[Any]) -> list[float]:
    """Check a single student's raw feature list and return clean floats.

    Args:
        feature_values: Values ordered exactly as :data:`FEATURE_NAMES`.

    Returns:
        The same values as floats, ready to build a DataFrame from.

    Raises:
        FeatureValidationError: On wrong length, non-numeric values, or NaN/inf.
    """
    # A str is technically a Sequence but is never valid input here, and numpy
    # arrays / pandas Series are valid but are not registered as Sequence.
    is_sequence = isinstance(feature_values, (Sequence, np.ndarray, pd.Series))
    if isinstance(feature_values, (str, bytes)) or not is_sequence:
        raise FeatureValidationError(
            f"Expected a sequence of {len(FEATURE_NAMES)} feature values, "
            f"got {type(feature_values).__name__}."
        )

    if len(feature_values) != len(FEATURE_NAMES):
        raise FeatureValidationError(
            f"Expected {len(FEATURE_NAMES)} feature values in FEATURE_NAMES order, "
            f"got {len(feature_values)}."
        )

    cleaned = [_coerce_to_float(v, name) for name, v in zip(FEATURE_NAMES, feature_values)]

    # NaN is rejected rather than passed through: current scikit-learn versions
    # accept NaN in a fitted forest and return a normal-looking probability, so
    # a missing field would quietly become a confident prediction.
    invalid = [
        FEATURE_NAMES[i] for i, v in enumerate(cleaned) if math.isnan(v) or math.isinf(v)
    ]
    if invalid:
        raise FeatureValidationError(
            f"Features must be finite numbers; got NaN or infinity for: {', '.join(invalid)}."
        )

    _check_soft_ranges(cleaned)
    return cleaned


def build_feature_frame(feature_values: Sequence[Any]) -> pd.DataFrame:
    """Turn one validated feature list into a single-row DataFrame.

    Always constructed with ``columns=FEATURE_NAMES`` so the column order the
    model was fitted on is reproduced exactly; sklearn rejects a reordered frame.
    """
    frame = pd.DataFrame([validate_feature_values(feature_values)], columns=FEATURE_NAMES)
    return _with_training_dtypes(frame)


def _with_training_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast integer-coded columns back to int64, as in the training CSV.

    Values are validated as floats first; a non-whole value in a code column
    (e.g. course 9119.5) is rejected rather than silently truncated.
    """
    int_columns = [c for c in frame.columns if c not in FLOAT_FEATURES]
    ints = frame[int_columns]
    fractional = ints.columns[(ints % 1 != 0).any(axis=0).to_numpy()]
    if len(fractional):
        raise FeatureValidationError(
            f"These features must be whole numbers: {', '.join(fractional)}."
        )
    return frame.astype({c: "int64" for c in int_columns})


def prepare_batch_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select, order, and validate the model columns out of an uploaded table.

    Args:
        df: An arbitrary DataFrame, typically parsed from a user's CSV/Excel
            upload. Extra columns are ignored.

    Returns:
        A numeric DataFrame with exactly :data:`FEATURE_NAMES` as columns, in order.

    Raises:
        FeatureValidationError: If the table is empty, columns are missing, or
            any required cell is non-numeric, NaN or infinite.
    """
    if not isinstance(df, pd.DataFrame):
        raise FeatureValidationError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise FeatureValidationError("The uploaded file contains no rows.")

    missing = [name for name in FEATURE_NAMES if name not in df.columns]
    if missing:
        raise FeatureValidationError(
            f"The uploaded file is missing {len(missing)} required column(s): {', '.join(missing)}."
        )

    features = df.loc[:, FEATURE_NAMES]

    # `errors="coerce"` turns unparseable text into NaN, so the NaN check below
    # catches bad text and genuinely empty cells in one pass.
    numeric = features.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    bad_mask = numeric.isna()
    if bad_mask.to_numpy().any():
        bad_rows = np.flatnonzero(bad_mask.any(axis=1).to_numpy())
        bad_columns = sorted(numeric.columns[bad_mask.any(axis=0).to_numpy()])
        # +2 converts a 0-based position into the spreadsheet line the user sees
        # (1-based, plus the header row).
        preview = ", ".join(str(int(i) + 2) for i in bad_rows[:10])
        suffix = " ..." if len(bad_rows) > 10 else ""
        raise FeatureValidationError(
            f"{len(bad_rows)} row(s) contain missing or non-numeric values in "
            f"column(s): {', '.join(bad_columns)}. First affected file row(s): {preview}{suffix}."
        )

    return _with_training_dtypes(numeric.astype(float))


# ---------------------------------------------------------------------------
# Public inference API
# ---------------------------------------------------------------------------


def predict_probabilities(
    feature_values: list,
    *,
    bundle: DropoutModelBundle | None = None,
) -> dict[str, float]:
    """Predict the probability of each class for one student.

    Args:
        feature_values: 36 values ordered exactly as :data:`FEATURE_NAMES`.
        bundle: Optional pre-loaded bundle, for tests. Keyword-only so existing
            positional callers are unaffected.

    Returns:
        A mapping of class name to probability, e.g. ``{"Dropout": 0.87, "Graduate": 0.13}``.

    Raises:
        FeatureValidationError: If the input is the wrong shape or not numeric.
        ModelLoadError: If the artifacts cannot be loaded.
    """
    model = _resolve(bundle)
    input_df = build_feature_frame(feature_values)

    try:
        probabilities = model.estimator.predict_proba(input_df)[0]
    except Exception:  # noqa: BLE001
        logger.exception("predict_proba failed for a single-student prediction.")
        raise

    # Column i of predict_proba lines up with class_labels[i]; see _resolve_class_labels.
    return {label: float(p) for label, p in zip(model.class_labels, probabilities)}


def predict_batch(
    df: pd.DataFrame,
    *,
    bundle: DropoutModelBundle | None = None,
) -> np.ndarray:
    """Predict the dropout probability for every row of a table.

    One vectorised ``predict_proba`` call over N rows is far cheaper than N
    single-row calls, because the per-call validation and tree-traversal setup
    is paid once instead of N times.

    Args:
        df: Table containing at least the :data:`FEATURE_NAMES` columns.
        bundle: Optional pre-loaded bundle, for tests.

    Returns:
        A 1-D array of dropout probabilities, one per input row, in input order.

    Raises:
        FeatureValidationError: If columns are missing or cells are unusable.
        ModelLoadError: If the artifacts cannot be loaded.
    """
    model = _resolve(bundle)
    features = prepare_batch_frame(df)

    try:
        probabilities = model.estimator.predict_proba(features)
    except Exception:  # noqa: BLE001
        logger.exception("predict_proba failed for a batch of %d rows.", len(features))
        raise

    logger.info("Scored a batch of %d students.", len(features))
    return probabilities[:, model.dropout_index]


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------


def _shap_contributions(
    model: DropoutModelBundle,
    input_df: pd.DataFrame,
) -> np.ndarray | None:
    """Per-feature signed contributions to this row's dropout probability.

    Returns ``None`` (rather than raising) if SHAP is unavailable or errors, so
    the caller can fall back to global importances.
    """
    if model.explainer is None:
        return None

    try:
        explanation = model.explainer(input_df)
        values = np.asarray(explanation.values)[0]
    except Exception:  # noqa: BLE001
        logger.warning("SHAP explanation failed; falling back to feature_importances_.", exc_info=True)
        return None

    # For a binary classifier, TreeExplainer returns one column of values per
    # class, shaped (n_features, n_classes). We keep the column belonging to
    # "Dropout" so a positive number always means "pushed dropout risk up".
    # A 1-D result means the explainer already returned a single output.
    if values.ndim > 1:
        values = values[:, model.dropout_index]

    if values.shape[0] != len(FEATURE_NAMES):
        logger.warning(
            "SHAP returned %d values for %d features; ignoring.", values.shape[0], len(FEATURE_NAMES)
        )
        return None
    return values


def _importance_contributions(model: DropoutModelBundle) -> np.ndarray | None:
    """Global feature importances, used only when SHAP is unavailable.

    These are a weaker substitute: they describe the model overall rather than
    this student, and they are unsigned, so the caller must not claim a
    direction when using them.
    """
    source = model.explain_model.named_steps["model"] if model.explain_model is not None else model.estimator
    importances = getattr(source, "feature_importances_", None)
    if importances is None:
        return None
    values = np.asarray(importances, dtype=float)
    return values if values.shape[0] == len(FEATURE_NAMES) else None


def explain_top_factors(
    feature_values: list,
    top_n: int = 3,
    *,
    bundle: DropoutModelBundle | None = None,
) -> list[dict]:
    """Return the ``top_n`` features that most affected this student's risk.

    Uses SHAP when available, which gives a signed, per-student contribution.
    If SHAP is missing or fails, it degrades to the model's global feature
    importances and marks the result ``approximate``.

    Args:
        feature_values: 36 values ordered exactly as :data:`FEATURE_NAMES`.
        top_n: How many factors to return; clamped to at least 1.
        bundle: Optional pre-loaded bundle, for tests.

    Returns:
        A list of dicts with keys ``factor``, ``impact``, ``direction`` and
        ``approximate``. Never raises for explanation-only problems; it returns
        an empty list if no explanation can be produced at all.
    """
    model = _resolve(bundle)
    input_df = build_feature_frame(feature_values)
    top_n = max(1, int(top_n))

    values = _shap_contributions(model, input_df)
    approximate = values is None
    if values is None:
        values = _importance_contributions(model)
    if values is None:
        logger.error("No SHAP explainer and no feature_importances_; returning no factors.")
        return []

    # Rank by magnitude: the biggest push matters most, in either direction.
    ranked = sorted(zip(FEATURE_NAMES, values), key=lambda item: abs(item[1]), reverse=True)

    factors: list[dict] = []
    for name, impact in ranked[:top_n]:
        if approximate:
            # Global importances have no sign, so claiming "raises"/"lowers"
            # here would be inventing information.
            direction = DIRECTION_UNKNOWN
        else:
            direction = DIRECTION_INCREASES if impact > 0 else DIRECTION_DECREASES
        factors.append({
            "factor": name,
            "impact": round(float(impact), 4),
            "direction": direction,
            "approximate": approximate,
        })
    return factors
