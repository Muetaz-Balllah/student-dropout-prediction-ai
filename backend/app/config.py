"""Settings from environment / .env.

Owner: Mohammed Hamzah
TODO: add pydantic-settings; document all keys in docs/setup.md.
"""
MODEL_ARTIFACT = "models/model.joblib"
PREPROCESSOR_ARTIFACT = "models/preprocessor.joblib"
EXPLAINER_ARTIFACT = "models/explainer.joblib"
DECISION_THRESHOLD = 0.5  # will be replaced by tuned value from ml.config

# LLM provider config (moved to llm/config.py).