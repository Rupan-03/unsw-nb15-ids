"""THE ONLY SCRIPT THAT OPENS THE FEBRUARY HOLD-OUT (Track A, confirmatory).

Run once, after results/frozen_config.json has been written by select_config.py and committed.
For every variant and seed: train on the January train part (early stopping on the January
validation part, exactly as in tuning), then predict every February row.
Saved per run (finished runs are skipped on a re-run):
  results/final/pred_<variant>_s<seed>.npz   predicted class (int8) for February and validation
  results/final/runs.jsonl                    one summary line per run
Also saved once: February true labels, cluster ids (identical feature rows) and the
"seen in January" mask for the H2 test: results/final/eval_meta.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, load_config, row_keys, sha256  # noqa: E402
from dedup import merge  # noqa: E402
from experiment import VARIANTS, build, features_for  # noqa: E402
from features import ordinal  # noqa: E402
from models import K, macro_f1, predict_proba, train_mlp  # noqa: E402
from tune import MAX_EPOCHS, PATIENCE, load_dev  # noqa: E402


def frozen_configs(res: Path) -> dict:
    f = json.loads((res / "frozen_config.json").read_text())
    best = f["best"]
    s3 = best["S3"]
    cfgs = {"S1": best["S1"], "S2": best["S2"], "S3": s3, "S3-noTTL": s3,
            # ablations: S2's own settings plus only the switched-on part of S3
            "S2+I1": {**best["S2"], "alpha": s3["alpha"]},
            "S2+I2": {**best["S2"], "beta": s3["beta"], "gamma": s3["gamma"]}}
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--random-cv-check", action="store_true",
                    help="W3: also train S2/S3 on a random (non-grouped) January split, seeds 0-2")
    ap.add_argument("--worker", action="store_true",
                    help="extra parallel worker: skip baselines/meta/error examples (done by the main process)")
    ap.add_argument("--threads", type=int, default=3,
                    help="CPU threads for PyTorch; results are bit-identical only for the same count")
    ap.add_argument("--dry-run", action="store_true",
                    help="pipeline check only: January validation stands in for February, 2 epochs, "
                         "writes to results/dryrun/; February is NOT opened")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    t0 = time.time()
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])
    out = res / ("dryrun/final" if a.dry_run else "final")
    out.mkdir(parents=True, exist_ok=True)
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    max_ep = 2 if a.dry_run else MAX_EPOCHS

    tr, va, feats = load_dev(cfg)
    if a.dry_run:
        dflt = {"lr": 1e-3, "batch_size": 2048, "dropout": 0.0, "hidden": 64, "k": 19,
                "alpha": 0.5, "beta": 0.5, "gamma": 1.0}
        cfgs = {v: dflt for v in VARIANTS}
        fe = va.copy()
        print("[final] DRY RUN: January validation used as the test set", flush=True)
    else:
        cfgs = frozen_configs(res)
        hold_file = cfg["evaluate"]["holdout_file"]
        h = sha256(hold_file)
        with open(out / "holdout_access.log", "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} opened {hold_file} sha256={h}\n")
        fe = pd.read_parquet(hold_file)
        print(f"[final] February rows {len(fe):,}; sha256 {h[:12]}", flush=True)

    meta = out / "eval_meta.npz"
    if not meta.exists() and not a.worker:
        dev = pd.concat([tr, va])
        fkeys = row_keys(fe)
        seen = np.isin(fkeys, row_keys(dev))
        _, cluster = np.unique(fkeys, return_inverse=True)
        # rows whose identical feature vector carries more than one class inside February
        n_lab = pd.Series(fe.y.to_numpy()).groupby(cluster).nunique().to_numpy()
        mixed = n_lab[cluster] > 1
        np.savez_compressed(meta, y=fe.y.to_numpy().astype(np.int8), cluster=cluster.astype(np.int64),
                            seen=seen, mixed=mixed, label=fe.label.to_numpy().astype(np.int8))
        print(f"[final] saved meta: {seen.mean():.1%} of February rows also appear in January", flush=True)

    merged = merge(tr)
    runs_f = out / "runs.jsonl"
    done = set()
    if runs_f.exists():
        done = {(r["variant"], r["seed"]) for r in map(json.loads, runs_f.read_text().splitlines())}

    def record(r):
        with open(runs_f, "a") as fh:
            fh.write(json.dumps(r) + "\n")

    # S0 sanity baselines (no training)
    if ("S0-majority", 0) not in done and not a.worker:
        maj = int(np.bincount(tr.y).argmax())
        yp = np.full(len(fe), maj, dtype=np.int8)
        np.savez_compressed(out / "pred_S0-majority_s0.npz", feb=yp)
        record({"variant": "S0-majority", "seed": 0, "feb_macro_f1": macro_f1(fe.y, yp)})
    prior = np.bincount(tr.y, minlength=K) / len(tr)
    for s in seeds:
        if ("S0-random", s) not in done and not a.worker:
            yp = np.random.default_rng(s).choice(K, size=len(fe), p=prior).astype(np.int8)
            np.savez_compressed(out / f"pred_S0-random_s{s}.npz", feb=yp)
            record({"variant": "S0-random", "seed": s, "feb_macro_f1": macro_f1(fe.y, yp)})

    # S1-DT: separate attack/normal detector (Kasongo & Sun's best binary model)
    cols = features_for("S1", feats, cfgs["S1"].get("k"))
    for s in seeds:
        if ("S1-DT-binary", s) in done or a.worker:
            continue
        Xtr, Xfe = ordinal(tr, fe, features=cols)
        dt = DecisionTreeClassifier(random_state=s).fit(Xtr, tr.label)
        yp = dt.predict(Xfe).astype(np.int8)
        np.savez_compressed(out / f"pred_S1-DT-binary_s{s}.npz", feb=yp)
        record({"variant": "S1-DT-binary", "seed": s, "feb_binary_accuracy": float((yp == fe.label).mean())})

    for v in a.variants:
        c = cfgs[v]
        pp = None
        for s in seeds:
            if (v, s) in done:
                print(f"[final] {v} seed {s} already done", flush=True)
                continue
            t = time.time()
            pp, X, Q, sw, w, gamma, hidden = build(v, c, tr, feats, merged)
            Xva = pp.transform(va)
            model, hist = train_mlp(X, Q, sw, Xva, va.y.to_numpy(), hidden=hidden,
                                    dropout=c.get("dropout", 0.0), lr=c["lr"], batch_size=c["batch_size"],
                                    max_epochs=max_ep, patience=PATIENCE, gamma=gamma, w=w, seed=s,
                                    tag=f"[{v} s{s}]")
            pva = predict_proba(model, Xva).argmax(1).astype(np.int8)
            pfe_prob = predict_proba(model, pp.transform(fe))
            pfe = pfe_prob.argmax(1).astype(np.int8)
            np.savez_compressed(out / f"pred_{v}_s{s}.npz", feb=pfe, val=pva,
                                feb_conf=pfe_prob.max(1).astype(np.float16))
            r = {"variant": v, "seed": s, "threads": a.threads, "val_macro_f1": macro_f1(va.y, pva),
                 "feb_macro_f1": macro_f1(fe.y, pfe), "epochs": len(hist),
                 "history": hist, "seconds": round(time.time() - t, 1)}
            record(r)
            print(f"[final] {v} seed {s}: val {r['val_macro_f1']:.4f} feb {r['feb_macro_f1']:.4f} "
                  f"({r['seconds']}s, total {time.time() - t0:.0f}s)", flush=True)

    # error examples for the report: most confident false alarms and missed attacks (seed 0)
    for v in ["S2", "S3"]:
        f = out / f"pred_{v}_s0.npz"
        if f.exists() and not a.worker and not (out / f"errors_{v}_s0.csv").exists():
            z = np.load(f)
            yp, conf = z["feb"], z["feb_conf"].astype(float)
            fa = np.flatnonzero((fe.y.to_numpy() == 0) & (yp != 0))
            miss = np.flatnonzero((fe.y.to_numpy() != 0) & (yp == 0))
            pick = np.concatenate([fa[np.argsort(-conf[fa])[:15]], miss[np.argsort(-conf[miss])[:15]]])
            ex = fe.iloc[pick].copy()
            ex.insert(0, "predicted", [CLASSES[i] for i in yp[pick]])
            ex.insert(1, "confidence", conf[pick].round(3))
            ex.insert(2, "kind", ["false alarm"] * min(15, len(fa)) + ["missed attack"] * min(15, len(miss)))
            ex.to_csv(out / f"errors_{v}_s0.csv", index=False)

    if a.random_cv_check:
        dev = pd.concat([tr, va]).reset_index(drop=True)
        rtr, rva = train_test_split(dev, test_size=0.2, stratify=dev.y, random_state=42)
        rtr, rva = rtr.reset_index(drop=True), rva.reset_index(drop=True)
        rmerged = merge(rtr)
        for v in ["S2", "S3"]:
            for s in [0, 1, 2]:
                key = (f"{v}-randomsplit", s)
                if key in done:
                    continue
                pp, X, Q, sw, w, gamma, hidden = build(v, cfgs[v], rtr, feats, rmerged)
                Xva = pp.transform(rva)
                model, hist = train_mlp(X, Q, sw, Xva, rva.y.to_numpy(), hidden=hidden,
                                        dropout=cfgs[v].get("dropout", 0.0), lr=cfgs[v]["lr"],
                                        batch_size=cfgs[v]["batch_size"], max_epochs=max_ep,
                                        patience=PATIENCE, gamma=gamma, w=w, seed=s, tag=f"[{v} random s{s}]")
                pva = predict_proba(model, Xva).argmax(1)
                pfe = predict_proba(model, pp.transform(fe)).argmax(1)
                record({"variant": f"{v}-randomsplit", "seed": s, "val_macro_f1": macro_f1(rva.y, pva),
                        "feb_macro_f1": macro_f1(fe.y, pfe), "epochs": len(hist)})
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
