"""Freeze the hyperparameters: best January-validation macro-F1 per tuned method.

Reads results/tuning/*.json, writes results/frozen_config.json and results/tuning_summary.csv.
Must be run (and committed) before evaluate_final.py.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_config  # noqa: E402
from experiment import TUNED  # noqa: E402


def main():
    res = Path(load_config()["paths"]["results_dir"])
    rows = []
    for f in sorted((res / "tuning").glob("*.json")):
        if f.name == "timing.json":
            continue
        r = json.loads(f.read_text())
        rows.append({"method": r["method"], "trial": f.stem, **r["config"],
                     "val_macro_f1": r.get("val_macro_f1"), "epochs_run": r.get("epochs_run"),
                     "best_epoch": r.get("best_epoch"), "seconds": r.get("seconds"),
                     "error": r.get("error", "")})
    df = pd.DataFrame(rows)
    df.to_csv(res / "tuning_summary.csv", index=False)
    best, info = {}, {}
    for m in TUNED:
        d = df[(df.method == m) & df.val_macro_f1.notna()]
        b = d.loc[d.val_macro_f1.idxmax()]
        keys = json.loads((res / "tuning" / f"{b.trial}.json").read_text())["config"]
        best[m] = keys
        info[m] = {"trial": b.trial, "val_macro_f1": float(b.val_macro_f1), "n_trials": int(len(d)),
                   "n_failed": int((df.method == m).sum() - len(d)),
                   "total_seconds": float(df[df.method == m].seconds.fillna(0).sum())}
        print(f"{m}: best {b.trial} val macro-F1 {b.val_macro_f1:.4f} {keys}")
    (res / "frozen_config.json").write_text(json.dumps({"best": best, "info": info}, indent=2))
    print("ALL DONE")


if __name__ == "__main__":
    main()
