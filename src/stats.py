"""Metrics, cluster bootstrap and the exact Wilcoxon signed-rank test (colloquium Section 8)."""
from __future__ import annotations

from itertools import product

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

K = 10


def scores(y, yp) -> dict:
    """Macro/weighted F1, accuracy, alert-view detection rate (DR) and false-alarm rate (FAR)."""
    y, yp = np.asarray(y), np.asarray(yp)
    p, r, f, n = precision_recall_fscore_support(y, yp, labels=range(K), zero_division=0)
    attack, alert = y != 0, yp != 0
    tp, fn = int((attack & alert).sum()), int((attack & ~alert).sum())
    fp, tn = int((~attack & alert).sum()), int((~attack & ~alert).sum())
    return {"macro_f1": float(f.mean()), "weighted_f1": float((f * n).sum() / n.sum()),
            "accuracy": float((y == yp).mean()),
            "DR": tp / max(tp + fn, 1), "FAR": fp / max(fp + tn, 1),
            "per_class_f1": f.tolist(), "per_class_precision": p.tolist(), "per_class_recall": r.tolist()}


def macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def cluster_bootstrap(y, preds: dict, cluster, B: int = 1000, seed: int = 0) -> dict:
    """Resample clusters (identical feature rows) with replacement; all methods on the same draws.

    preds: name -> predicted labels. Returns name -> array of B macro-F1 values.
    Uses per-cluster confusion counts, so each draw costs O(G * K^2) and not O(N).
    """
    y = np.asarray(y).astype(np.int64)
    cluster = np.asarray(cluster).astype(np.int64)
    G = int(cluster.max()) + 1
    compact = {}
    for name, yp in preds.items():
        # per cluster, counts of each (true, pred) cell, stored sparsely
        u, c = np.unique(cluster * (K * K) + y * K + np.asarray(yp).astype(np.int64), return_counts=True)
        compact[name] = ((u // (K * K)).astype(np.int32), (u % (K * K)).astype(np.int16),
                         c.astype(np.float64))
    rng = np.random.default_rng(seed)
    out = {name: np.empty(B) for name in preds}
    for b in range(B):  # one draw of clusters, used for every method (paired comparison)
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float64)
        for name, (g, cell, c) in compact.items():
            cm = np.bincount(cell, weights=c * w[g], minlength=K * K).reshape(K, K)
            out[name][b] = macro_f1_from_cm(cm)
    return out


def ci(v, level=0.95):
    lo, hi = np.quantile(v, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def wilcoxon_exact(d) -> dict:
    """Exact two-sided Wilcoxon signed-rank test on paired seed differences (ties: average ranks)."""
    d = np.asarray([x for x in d if x != 0], dtype=float)
    S = len(d)
    if S == 0:
        return {"W_plus": 0.0, "p": 1.0, "S": 0}
    ranks = np.argsort(np.argsort(np.abs(d))).astype(float) + 1
    for v in np.unique(np.abs(d)):  # average ranks for ties
        m = np.abs(d) == v
        ranks[m] = ranks[m].mean()
    w_obs = ranks[d > 0].sum()
    mean = S * (S + 1) / 4
    count = 0
    for signs in product([0, 1], repeat=S):
        w = ranks[np.array(signs, dtype=bool)].sum()
        if abs(w - mean) >= abs(w_obs - mean) - 1e-12:
            count += 1
    return {"W_plus": float(w_obs), "p": min(1.0, count / 2 ** S), "S": S}


def confusion(y, yp):
    return confusion_matrix(y, yp, labels=range(K))
