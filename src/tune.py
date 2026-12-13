"""Random search on the January data only (train part -> validation part).

Every tuned method (S1, S2, S3) gets the same number of trials and the same epoch budget.
Each trial is written to <out>/tuning/<method>_<i>.json as soon as it ends; finished trials are
skipped on a re-run. Usage:
  python -u src/tune.py --out <dir> --trials 10            # full search
  python -u src/tune.py --out <dir> --time-one             # time one S2 epoch, then stop
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_config  # noqa: E402
from dedup import merge  # noqa: E402
from experiment import TUNED, build  # noqa: E402
from models import device, macro_f1, predict_proba, train_mlp  # noqa: E402

MAX_EPOCHS, PATIENCE = 60, 10


def sample_space(method: str, rng: np.random.Generator) -> dict:
    c = {"lr": float(10 ** rng.uniform(-4, np.log10(3e-3))),
         "batch_size": int(rng.choice([512, 1024, 2048]))}
    if method == "S1":
        c["hidden"] = int(rng.choice([32, 64, 128, 256]))
        c["k"] = int(rng.choice([10, 15, 19, 25]))
    else:
        c["dropout"] = float(rng.choice([0.0, 0.1, 0.2]))
    if method == "S3":
        c["alpha"] = float(rng.choice([0.0, 0.5, 1.0]))
        c["beta"] = float(rng.choice([0.0, 0.5, 1.0]))
        c["gamma"] = float(rng.choice([0.0, 1.0, 2.0]))
    return c


def load_dev(cfg):
    dev = pd.read_parquet(cfg["paths"]["dev_file"])
    part = pd.read_parquet(Path(cfg["paths"]["data_dir"]) / "dev" / "split.parquet").part.to_numpy()
    feats = json.loads((Path(cfg["paths"]["results_dir"]) / "features.json").read_text())
    return dev[part == "train"].reset_index(drop=True), dev[part == "val"].reset_index(drop=True), feats


def run_trial(method, c, tr, va, feats, merged, seed=0, max_epochs=MAX_EPOCHS, log=print, tag=""):
    t = time.time()
    pp, X, Q, s, w, gamma, hidden = build(method, c, tr, feats, merged)
    Xva = pp.transform(va)
    model, hist = train_mlp(X, Q, s, Xva, va.y.to_numpy(), hidden=hidden, dropout=c.get("dropout", 0.0),
                            lr=c["lr"], batch_size=c["batch_size"], max_epochs=max_epochs,
                            patience=PATIENCE, gamma=gamma, w=w, seed=seed, log=log, tag=tag)
    f1 = macro_f1(va.y.to_numpy(), predict_proba(model, Xva).argmax(1))
    return {"method": method, "config": c, "val_macro_f1": f1, "epochs_run": len(hist),
            "best_epoch": int(np.argmax([h["val_macro_f1"] for h in hist]) + 1),
            "n_train_rows": int(len(X)), "n_inputs": int(X.shape[1]),
            "seconds": round(time.time() - t, 1), "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--time-one", action="store_true")
    ap.add_argument("--method", choices=TUNED, help="tune only this method (for parallel runs)")
    ap.add_argument("--reverse", action="store_true",
                    help="work through the same trial list from the end (a second parallel worker)")
    a = ap.parse_args()
    cfg = load_config()
    out = Path(a.out) / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[tune] device {device()}", flush=True)
    tr, va, feats = load_dev(cfg)
    merged = merge(tr)
    print(f"[tune] train rows {len(tr):,} (merged {len(merged[0]):,}), val rows {len(va):,} "
          f"({time.time() - t0:.0f}s)", flush=True)

    if a.time_one:
        c = {"lr": 3e-4, "batch_size": 1024, "dropout": 0.0}
        r = run_trial("S2", c, tr, va, feats, merged, max_epochs=2, tag="[time S2]")
        r.pop("history")
        r["seconds_per_epoch"] = r["seconds"] / 2
        (out / "timing.json").write_text(json.dumps(r, indent=2))
        print(json.dumps(r, indent=2), flush=True)
        print("ALL DONE", flush=True)
        return

    for method in ([a.method] if a.method else TUNED):
        rng = np.random.default_rng(2026)  # fixed, so the trial list is the same on every re-run
        configs = [sample_space(method, rng) for _ in range(a.trials)]
        order = range(a.trials - 1, -1, -1) if a.reverse else range(a.trials)
        for i in order:
            c = configs[i]
            f = out / f"{method}_{i:02d}.json"
            if f.exists():
                print(f"[tune] {method} trial {i} already done, skipped", flush=True)
                continue
            print(f"[tune] {method} trial {i + 1}/{a.trials} {c} ({time.time() - t0:.0f}s)", flush=True)
            try:
                r = run_trial(method, c, tr, va, feats, merged, tag=f"[{method} {i}]")
            except Exception as e:  # a failed trial is logged, not hidden
                r = {"method": method, "config": c, "error": repr(e)}
                print(f"[tune] FAILED {method} trial {i}: {e!r}", flush=True)
            f.write_text(json.dumps(r, indent=1))
            if "val_macro_f1" in r:
                print(f"[tune] {method} trial {i}: val macro-F1 {r['val_macro_f1']:.4f}, "
                      f"{r['epochs_run']} epochs, {r['seconds']}s", flush=True)
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
