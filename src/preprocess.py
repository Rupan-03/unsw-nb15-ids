"""Preprocessing fitted on training rows only (colloquium Section 7, steps 3-6).

3. rare `proto` values (< 20 training rows) -> "infrequent" bucket; unseen values -> all-zero
4. one-hot for proto, service, state
5. log(1 + x) for numeric features that are >= 0, have > 2 distinct values and skewness > 2
6. min-max scaling to [0, 1] (values outside the training range are clipped)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.preprocessing import OneHotEncoder

from data import CAT_COLS


class Preprocessor:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.cat = [c for c in self.features if c in CAT_COLS]
        self.num = [c for c in self.features if c not in CAT_COLS]

    def fit(self, df: pd.DataFrame):
        X = df[self.num].to_numpy(dtype=np.float64)
        self.log_cols = []
        for i, c in enumerate(self.num):
            v = X[:, i]
            if v.min() >= 0 and len(np.unique(v[:200000])) > 2 and skew(v) > 2:
                self.log_cols.append(c)
        self._log_idx = np.array([self.num.index(c) for c in self.log_cols], dtype=int)
        X = self._log(X)
        self.min_ = X.min(axis=0)
        rng = X.max(axis=0) - self.min_
        self.scale_ = np.where(rng > 0, rng, 1.0)
        self.enc = None
        if self.cat:
            self.enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                     sparse_output=False, dtype=np.float32)
            self.enc.fit(df[self.cat].astype(str))
        return self

    def _log(self, X):
        X = X.copy()
        if len(self._log_idx):
            X[:, self._log_idx] = np.log1p(np.clip(X[:, self._log_idx], 0, None))
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._log(df[self.num].to_numpy(dtype=np.float64))
        X = np.clip((X - self.min_) / self.scale_, 0.0, 1.0).astype(np.float32)
        if self.enc is not None:
            X = np.hstack([X, self.enc.transform(df[self.cat].astype(str))])
        return X

    def describe(self) -> dict:
        return {"features": self.features, "log1p_columns": self.log_cols,
                "n_inputs": len(self.num) + (len(self.enc.get_feature_names_out()) if self.enc else 0)}
