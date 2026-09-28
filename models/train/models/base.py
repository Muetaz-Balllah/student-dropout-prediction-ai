"""The four hooks a training script must supply. The shared pipeline calls only these."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class ModelSpec(ABC):
    name: str
    search_space: dict[str, list]

    @abstractmethod
    def prepare(
        self,
        frame: pd.DataFrame,
        categorical_columns: list[str],
        category_source: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return the frame in the shape this model expects."""

    @abstractmethod
    def build(self, categorical_columns: list[str], **overrides: Any) -> Any:
        """Return a fresh, unfitted estimator."""

    @abstractmethod
    def with_class_weight(self, estimator: Any, y_train: pd.Series) -> Any:
        """Return a clone of a tuned estimator with class weighting enabled."""

    @abstractmethod
    def clone_for_columns(self, estimator: Any, categorical_columns: list[str]) -> Any:
        """Rebuild a tuned estimator for a different feature subset."""

    @abstractmethod
    def library_versions(self) -> dict[str, str]:
        """Library versions recorded inside the saved artifact."""
