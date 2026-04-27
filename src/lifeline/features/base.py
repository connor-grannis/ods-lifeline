"""Feature builder interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class FeatureBuilder(ABC):
    name: str
    version: str

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder": ...

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
