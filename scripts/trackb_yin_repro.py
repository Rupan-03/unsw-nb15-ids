"""Track B check (exploratory): reproduce Yin et al. (2023) IGRF-RFE + MLP under their own protocol.

Their protocol (paper Table 4, as summarised in the colloquium): official files, 6 classes
(Analysis, Backdoor, Shellcode, Worms removed), training duplicates removed, testing file split
into validation and test, MLP 2x128, Adam lr 3e-4, batch 64, up to 300 epochs, patience 30.
Training duplicates are removed only for feature ranking; the MLP trains on all training rows.
Approximations (documented in the report): the testing file is split 50/50 stratified (seed 0)
into validation/test; the extra Normal copies they added are not reproduced; early stopping
watches validation macro-F1. Target: about 84 % test accuracy (their reported 84.24 %).
Output: results/trackb_yin_repro.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import FEATURES, load_config, load_official, sha256  # noqa: E402
from features import igrf_rfe  # noqa: E402
from models import predict_proba, train_mlp  # noqa: E402
from preprocess import Preprocessor  # noqa: E402

KEEP = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance"]
SEEDS = [0, 1, 2]


def main():
    t0 = time.time()
    cfg = load_config()
    d = Path(cfg["paths"]["official_dir"])
    for f in ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"]:
        assert sha256(d / f) == cfg["sha256"][f], f
    tr = load_official(d / "UNSW_NB15_training-set.csv")
    te = load_official(d / "UNSW_NB15_testing-set.csv")
    tr, te = tr[tr.attack_cat.isin(KEEP)].copy(), te[te.attack_cat.isin(KEEP)].copy()
    remap = {c: i for i, c in enumerate(KEEP)}
    tr["y"], te["y"] = tr.attack_cat.map(remap), te.attack_cat.map(remap)
    tr = tr.reset_index(drop=True)
    # Yin et al. remove training duplicates only before ranking features; the MLP is trained on all
    # training rows (170,332 + 40,325 + 40,325 = 68:16:16, as in their Table 4).
    trd = tr.drop_duplicates(subset=FEATURES + ["y"]).reset_index(drop=True)
    va, ts = train_test_split(te, test_size=0.5, stratify=te.y, random_state=0)
    print(f"[yin] train {len(tr):,} (dedup for feature ranking: {len(trd):,}); val {len(va):,}; "
          f"test {len(ts):,}", flush=True)

    prev = Path(cfg["paths"]["results_dir"], "trackb_yin_repro_v1_dedup_training.json")
    if "--reuse-features" in sys.argv and prev.exists():
        feats = json.loads(prev.read_text())["features"]  # same IGRF-RFE input and seeds -> same result
        print(f"[yin] reusing {len(feats)} IGRF-RFE features from {prev.name}", flush=True)
    else:
        feats = igrf_rfe(trd, trd.y.to_numpy(), log=lambda m: print(m, flush=True))["features"]
    pp = Preprocessor(feats).fit(tr)
    X, Xva, Xts = pp.transform(tr), pp.transform(va), pp.transform(ts)
    Q = np.eye(len(KEEP), dtype=np.float32)[tr.y.to_numpy()]
    runs = []
    for s in SEEDS:
        m, hist = train_mlp(X, Q, np.ones(len(X)), Xva, va.y.to_numpy(), lr=3e-4, batch_size=64,
                            max_epochs=300, patience=30, seed=s, tag=f"[yin seed {s}]",
                            log=lambda m: print(m, flush=True))
        yp = predict_proba(m, Xts).argmax(1)
        r = {"seed": s, "epochs": len(hist), "test_accuracy": accuracy_score(ts.y, yp),
             "test_weighted_f1": f1_score(ts.y, yp, average="weighted"),
             "test_macro_f1": f1_score(ts.y, yp, average="macro"),
             "per_class_f1": dict(zip(KEEP, f1_score(ts.y, yp, average=None, labels=range(6)).round(4)))}
        print(f"[yin] seed {s}: acc {r['test_accuracy']:.4f} wF1 {r['test_weighted_f1']:.4f} "
              f"mF1 {r['test_macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        runs.append(r)
    acc = [r["test_accuracy"] for r in runs]
    out = {"protocol": "Yin et al. 6-class, approximated (see docstring)", "features": feats,
           "n_features": len(feats), "n_train": len(tr), "n_train_dedup_for_ranking": len(trd), "n_val": len(va), "n_test": len(ts),
           "runs": runs, "accuracy_mean": float(np.mean(acc)), "accuracy_sd": float(np.std(acc, ddof=1)),
           "paper_accuracy": 0.8424, "seconds": round(time.time() - t0, 1)}
    Path(cfg["paths"]["results_dir"], "trackb_yin_repro.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[yin] mean accuracy {out['accuracy_mean']:.4f} ± {out['accuracy_sd']:.4f} (paper 0.8424)")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
