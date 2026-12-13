"""Feature selection.

S1: XGBoost importance (Kasongo & Sun 2020) -> top 19 features.
S2/S3: IGRF-RFE (Yin et al. 2023, colloquium Algorithm 1):
    information gain > 0.25 bits  OR  random-forest importance > 0.02 (1000 trees),
    plus proto/service/state, then recursive elimination of numeric features scored by the
    macro-F1 of a 100-tree random forest on an inner validation split.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from data import CAT_COLS, FEATURES


def ordinal(train: pd.DataFrame, *others: pd.DataFrame, features=FEATURES):
    """Numbers for trees: categorical columns -> integer codes learned on `train` (unseen -> -1)."""
    outs = []
    maps = {c: {v: i for i, v in enumerate(pd.unique(train[c]))} for c in features if c in CAT_COLS}
    for d in (train,) + others:
        X = d[features].copy()
        for c, mp in maps.items():
            X[c] = X[c].map(mp).fillna(-1).astype(np.int32)
        outs.append(X.to_numpy(dtype=np.float32))
    return outs if others else outs[0]


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def information_gain(x: pd.Series, y: np.ndarray, bins: int = 10) -> float:
    """IG(Y; X) = H(Y) - H(Y | X); numeric X cut into 10 equal-frequency bins."""
    if x.name in CAT_COLS:
        xb = x.astype(str).to_numpy()
    else:
        xb = pd.qcut(x.rank(method="first"), q=bins, labels=False).to_numpy()
    df = pd.DataFrame({"x": xb, "y": y})
    hy = entropy(np.bincount(y) / len(y))
    hyx = 0.0
    for _, g in df.groupby("x"):
        hyx += len(g) / len(df) * entropy(np.bincount(g.y.to_numpy()) / len(g))
    return hy - hyx


def xgb_select(train: pd.DataFrame, k: int = 19, seed: int = 0, log=print) -> tuple[list[str], pd.Series]:
    from xgboost import XGBClassifier
    t = time.time()
    X = ordinal(train)
    model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="hist",
                          random_state=seed, n_jobs=-1, importance_type="gain")
    model.fit(X, train["y"].to_numpy())
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    log(f"[xgb-fs] fitted in {time.time() - t:.0f}s; top-{k}: {list(imp.index[:k])}")
    return list(imp.index[:k]), imp


def _rf_score(Xf, yf, Xv, yv, cols, seed=0):
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(Xf[:, cols], yf)
    return f1_score(yv, rf.predict(Xv[:, cols]), average="macro", labels=np.unique(yf))


def igrf_rfe(T: pd.DataFrame, y: np.ndarray, ig_thr=0.25, rf_thr=0.02, patience=5,
             drop: tuple = (), seed: int = 43, log=print) -> dict:
    """T: merged training rows (one per distinct feature vector); y: their majority labels."""
    t0 = time.time()
    feats = [f for f in FEATURES if f not in drop]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_idx, in_idx = next(skf.split(np.zeros(len(y)), y))
    Tfit, Tin, yfit, yin = T.iloc[fit_idx], T.iloc[in_idx], y[fit_idx], y[in_idx]

    ig = pd.Series({f: information_gain(Tfit[f].reset_index(drop=True), yfit) for f in feats})
    Xf, Xv = ordinal(Tfit, Tin, features=feats)
    rf = RandomForestClassifier(n_estimators=1000, random_state=0, n_jobs=-1)
    rf.fit(Xf, yfit)
    imp = pd.Series(rf.feature_importances_, index=feats)
    log(f"[igrf] IG + RF(1000) importances in {time.time() - t0:.0f}s")
    F = sorted(set(ig[ig > ig_thr].index) | set(imp[imp > rf_thr].index) | set(CAT_COLS) - set(drop),
               key=feats.index)
    idx = {f: i for i, f in enumerate(feats)}
    start = list(F)
    best = _rf_score(Xf, yfit, Xv, yin, [idx[f] for f in F])
    best_set, wait, history = list(F), 0, [{"removed": None, "n": len(F), "score": best}]
    log(f"[igrf] candidates {len(F)} -> start macro-F1 {best:.4f}")
    cur = list(F)
    # Elimination: always remove the feature whose removal scores best; keep the best set seen;
    # stop after `patience` removals in a row without improvement (see CHANGES.md, item 4).
    while wait < patience and any(f not in CAT_COLS for f in cur):
        scores = {f: _rf_score(Xf, yfit, Xv, yin, [idx[g] for g in cur if g != f])
                  for f in cur if f not in CAT_COLS}
        f_star = max(scores, key=scores.get)
        cur.remove(f_star)
        history.append({"removed": f_star, "n": len(cur), "score": scores[f_star]})
        if scores[f_star] >= best:
            best, best_set, wait = scores[f_star], list(cur), 0
        else:
            wait += 1
        log(f"[igrf] removed {f_star:18s} n={len(cur):2d} macro-F1={scores[f_star]:.4f} "
            f"best={best:.4f} wait={wait} ({time.time() - t0:.0f}s)")
    return {"features": best_set, "candidates": start, "best_score": best, "ig": ig.to_dict(),
            "rf_importance": imp.to_dict(), "history": history, "seconds": time.time() - t0}
