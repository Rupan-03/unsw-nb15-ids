"""Shared definition of every solution and variant, used by tune.py and evaluate_final.py.

Variants (colloquium Sections 5-6):
  S1        XGBoost top-k features + ANN (1 hidden layer), cross-entropy on all rows
  S2        IGRF-RFE features + MLP 2x128, cross-entropy on all rows (unmerged)
  S2+I1     S2 trained on merged rows with soft labels, weight m^alpha
  S2+I2     S2 trained on all rows with class-weighted focal loss (beta, gamma)
  S3        S2 + I1 + I2
  S3-noTTL  S3 without sttl, dttl, ct_state_ttl (robustness test I4 / H3)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dedup import merge, soft_labels
from models import K, class_weights
from preprocess import Preprocessor

VARIANTS = ["S1", "S2", "S2+I1", "S2+I2", "S3", "S3-noTTL"]
TUNED = ["S1", "S2", "S3"]  # each gets the same search budget; ablations reuse S3's alpha/beta/gamma


def features_for(variant: str, feats: dict, k: int | None = None) -> list[str]:
    if variant == "S1":
        ranking = sorted(feats["S1_xgb_importance"], key=feats["S1_xgb_importance"].get, reverse=True)
        return ranking[: (k or 19)]
    if variant == "S3-noTTL":
        return feats["S3_noTTL"]
    return feats["S2_igrf_rfe"]


def uses_merge(variant):
    return variant in ("S2+I1", "S3", "S3-noTTL")


def uses_focal(variant):
    return variant in ("S2+I2", "S3", "S3-noTTL")


def build(variant: str, cfg: dict, train: pd.DataFrame, feats: dict, merged=None):
    """Return (preprocessor, X, Q, s, w, gamma, hidden) for training one variant.

    cfg holds the hyperparameters: k (S1), hidden (S1), alpha, beta, gamma.
    Class counts for w are always the unmerged training counts (colloquium Eq. 1).
    """
    cols = features_for(variant, feats, cfg.get("k"))
    class_counts = np.bincount(train["y"].to_numpy(), minlength=K)
    # Rows are merged on all 41 features (identical flow records), as in the colloquium.
    uniq, counts, m = merged if merged is not None else merge(train)
    if uses_merge(variant):
        rows, Q, s = uniq, soft_labels(counts), m.astype(np.float64) ** cfg.get("alpha", 1.0)
    else:
        rows = train
        Q = np.eye(K, dtype=np.float32)[train["y"].to_numpy()]
        s = np.ones(len(train))
    # Preprocessing is fitted on the distinct training rows for every variant, so S2 and S3
    # share exactly the same input transformation (only data weighting and loss differ).
    pp = Preprocessor(cols).fit(uniq)
    X = pp.transform(rows)
    if uses_focal(variant):
        w, gamma = class_weights(class_counts, cfg.get("beta", 0.0)), cfg.get("gamma", 0.0)
    else:
        w, gamma = np.ones(K), 0.0
    hidden = (cfg["hidden"],) if variant == "S1" else (128, 128)
    return pp, X, Q, s, w, gamma, hidden
