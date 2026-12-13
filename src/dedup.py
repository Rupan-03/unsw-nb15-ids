"""Improvement I1: merge identical training rows into one example with a soft label.

For merged row j: m_j = number of copies, c_jk = copies with class k,
soft label q_jk = c_jk / m_j, weight s_j = m_j ** alpha (colloquium Section 6, Eq. 1).
For feature ranking each merged row gets its majority class; ties go to the class with fewer
training records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import CLASSES, row_keys


def merge(df: pd.DataFrame, n_classes: int = len(CLASSES)):
    """Return (unique rows DataFrame, counts array M x K, copies m)."""
    keys = row_keys(df)
    codes, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    counts = np.zeros((len(codes), n_classes), dtype=np.int64)
    np.add.at(counts, (inv, df["y"].to_numpy()), 1)
    uniq = df.iloc[first].reset_index(drop=True)
    m = counts.sum(axis=1)
    return uniq, counts, m


def soft_labels(counts: np.ndarray) -> np.ndarray:
    return counts / counts.sum(axis=1, keepdims=True)


def majority_label(counts: np.ndarray, class_totals: np.ndarray) -> np.ndarray:
    """Majority class per merged row; ties -> class with fewer training records."""
    # add a tiny bonus that prefers rarer classes, smaller than one count
    bonus = 1e-6 * (class_totals.max() - class_totals) / max(class_totals.max(), 1)
    return np.argmax(counts + bonus[None, :], axis=1)
