"""Independent checks (colloquium Section 10). Run: python -m pytest -q tests"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import CLASSES, CLASS_TO_ID, FEATURES, clean_attack_cat, load_config, row_keys  # noqa: E402
from dedup import majority_label, merge, soft_labels  # noqa: E402
from models import MLP, class_weights, predict_proba, train_mlp, weighted_focal_loss  # noqa: E402
from preprocess import Preprocessor  # noqa: E402

CFG = load_config()


# ---------- data and target checks ----------
def test_class_roundtrip():
    assert len(CLASSES) == 10 and len(set(CLASSES)) == 10
    assert [CLASSES[CLASS_TO_ID[c]] for c in CLASSES] == CLASSES


def test_attack_cat_cleaning():
    raw = pd.Series([" Fuzzers", " Fuzzers ", "Backdoors", None, " Reconnaissance ", "Worms"])
    assert clean_attack_cat(raw).tolist() == ["Fuzzers", "Fuzzers", "Backdoor", "Normal",
                                              "Reconnaissance", "Worms"]
    with pytest.raises(ValueError):
        clean_attack_cat(pd.Series(["Spam"]))


def test_inputs_exclude_targets_and_ids():
    assert len(FEATURES) == 41
    for bad in ["id", "label", "attack_cat", "y", "srcip", "dstip", "sport", "dsport", "stime", "ltime"]:
        assert bad not in FEATURES


# ---------- leak checks ----------
def test_holdout_path_only_in_allowed_files():
    allowed = {"evaluate_final.py", "split_tracks.py"}
    offenders = []
    for p in list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        if p.name in allowed:
            continue
        if re.search(r"holdout|february\.parquet", p.read_text()):
            offenders.append(p.name)
    assert offenders == [], f"hold-out referenced in {offenders}"


def test_holdout_is_read_only():
    f = CFG["evaluate"]["holdout_file"]
    if not os.path.exists(f):
        pytest.skip("hold-out not created on this machine")
    assert not os.access(f, os.W_OK)


def test_group_split_has_no_shared_rows():
    sp = Path(CFG["paths"]["data_dir"]) / "dev" / "split.parquet"
    if not sp.exists():
        pytest.skip("split not created yet")
    s = pd.read_parquet(sp)
    tr = set(s.key[s.part == "train"])
    va = set(s.key[s.part == "val"])
    assert len(tr & va) == 0


def test_preprocessor_fits_on_train_only():
    tr = pd.DataFrame({f: np.arange(100, dtype=float) for f in FEATURES})
    for c in ["proto", "service", "state"]:
        tr[c] = "tcp"
    te = tr.copy()
    te["dur"] = 1e9  # far outside the training range
    te["proto"] = "never_seen"
    pp = Preprocessor(FEATURES).fit(tr)
    Xte = pp.transform(te)
    assert Xte.max() <= 1.0 and Xte.min() >= 0.0
    assert np.isfinite(Xte).all()


# ---------- improvement I1 / I2: merging and loss ----------
def _toy():
    rng = np.random.default_rng(0)
    base = pd.DataFrame({f: rng.integers(0, 3, 30).astype(float) for f in FEATURES})
    for c in ["proto", "service", "state"]:
        base[c] = "x"
    df = pd.concat([base, base.iloc[:10], base.iloc[:5]], ignore_index=True)
    df["y"] = rng.integers(0, 10, len(df))
    return df


def test_merge_counts_and_soft_labels():
    df = _toy()
    uniq, counts, m = merge(df)
    assert counts.sum() == len(df)
    assert len(uniq) == len(np.unique(row_keys(df)))
    q = soft_labels(counts)
    assert np.allclose(q.sum(1), 1.0)
    # ties go to the class with fewer records
    c = np.array([[1, 1, 0]])
    assert majority_label(c, np.array([100, 5, 1]))[0] == 1


def test_loss_identity_merged_equals_ce():
    """alpha=1, beta=0, gamma=0 on merged rows == ordinary cross-entropy on all rows."""
    df = _toy()
    torch.manual_seed(0)
    keys = row_keys(df)
    uniq, counts, m = merge(df)
    ukeys = row_keys(uniq)
    logits_u = torch.randn(len(uniq), 10, dtype=torch.float64)
    # the same logits for every copy of a row
    pos = {k: i for i, k in enumerate(ukeys)}
    logits_all = logits_u[[pos[k] for k in keys]]
    ce = Fn.cross_entropy(logits_all, torch.as_tensor(df.y.to_numpy()), reduction="mean")
    s = torch.as_tensor(m, dtype=torch.float64)
    merged = weighted_focal_loss(logits_u, torch.as_tensor(soft_labels(counts)), s,
                                 torch.ones(10, dtype=torch.float64), 0.0, float(s.mean()))
    assert abs(float(merged) - float(ce)) < 1e-10


def test_equal_batches_average_to_full_objective():
    torch.manual_seed(1)
    M = 40
    logits = torch.randn(M, 10, dtype=torch.float64)
    q = torch.softmax(torch.randn(M, 10, dtype=torch.float64), 1)
    s = torch.rand(M, dtype=torch.float64) * 5 + 0.5
    w = torch.rand(10, dtype=torch.float64) + 0.5
    full = weighted_focal_loss(logits, q, s, w, 2.0, float(s.mean()))
    parts = [weighted_focal_loss(logits[i:i + 8], q[i:i + 8], s[i:i + 8], w, 2.0, float(s.mean()))
             for i in range(0, M, 8)]
    assert abs(float(torch.stack(parts).mean()) - float(full)) < 1e-12


def test_class_weights():
    w = class_weights(np.array([80, 15, 5]), beta=1.0)
    assert np.allclose(w, [100 / 240, 100 / 45, 100 / 15])
    assert np.allclose(class_weights(np.array([80, 15, 5]), beta=0.0), 1.0)


def test_focal_term_values():
    # p_true = 0.8, gamma = 2 -> 0.2^2 * -log 0.8 = 0.00893 (colloquium Section 8.2)
    logits = torch.log(torch.tensor([[0.8, 0.2]], dtype=torch.float64))
    q = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    v = weighted_focal_loss(logits, q, torch.ones(1, dtype=torch.float64),
                            torch.ones(2, dtype=torch.float64), 2.0, 1.0)
    assert abs(float(v) - 0.04 * -np.log(0.8)) < 1e-12


# ---------- repeatability ----------
def test_same_seed_same_model_different_seed_different():
    rng = np.random.default_rng(0)
    X = rng.random((400, 12)).astype(np.float32)
    y = rng.integers(0, 10, 400)
    Q = np.eye(10)[y]
    kw = dict(hidden=(16,), max_epochs=3, patience=5, batch_size=64, log=lambda *a: None)
    m1, _ = train_mlp(X, Q, np.ones(400), X[:100], y[:100], seed=0, **kw)
    m2, _ = train_mlp(X, Q, np.ones(400), X[:100], y[:100], seed=0, **kw)
    m3, _ = train_mlp(X, Q, np.ones(400), X[:100], y[:100], seed=1, **kw)
    p1, p2, p3 = (predict_proba(m, X) for m in (m1, m2, m3))
    assert np.array_equal(p1, p2)
    assert not np.allclose(p1, p3)


# ---------- statistics (colloquium Section 8.4) ----------
from stats import cluster_bootstrap, macro_f1_from_cm, scores, wilcoxon_exact  # noqa: E402


def test_wilcoxon_colloquium_example():
    r = wilcoxon_exact([0.02, 0.03, -0.01, 0.04, 0.015])
    assert r["W_plus"] == 14 and abs(r["p"] - 0.125) < 1e-12
    assert abs(wilcoxon_exact([0.1] * 10)["p"] - 2 / 1024) < 1e-12


def test_scores_alert_view_example():
    # 100 flows, 40 attacks: TP=30, FN=10, FP=6, TN=54 (colloquium worked example)
    y = np.array([1] * 40 + [0] * 60)
    yp = np.array([1] * 30 + [0] * 10 + [2] * 6 + [0] * 54)
    s = scores(y, yp)
    assert abs(s["DR"] - 0.75) < 1e-12 and abs(s["FAR"] - 0.10) < 1e-12


def test_cm_macro_f1_matches_sklearn_and_bootstrap_identity():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, yp = rng.integers(0, 10, 500), rng.integers(0, 10, 500)
    from stats import confusion
    assert abs(macro_f1_from_cm(confusion(y, yp)) -
               f1_score(y, yp, average="macro", labels=range(10), zero_division=0)) < 1e-12
    # bootstrap values are spread around the point estimate
    bs = cluster_bootstrap(y, {"a": yp}, np.arange(500), B=200)["a"]
    assert bs.min() < macro_f1_from_cm(confusion(y, yp)) < bs.max()
