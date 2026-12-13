"""Freeze the hyperparameters per tuned method (January validation only).

Rule: the 3 best trials (seed 0) are re-trained with seeds 1 and 2 (src/recheck.py); the trial with
the best mean macro-F1 over seeds 0-2 is frozen. Without re-check files the seed-0 best is used.
Reads results/tuning/*.json and results/tuning/recheck/*.json, writes results/frozen_config.json,
results/tuning_summary.csv and results/recheck_summary.csv.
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
    rc = []
    for f in sorted((res / "tuning" / "recheck").glob("*.json")):
        r = json.loads(f.read_text())
        rc.append({"method": r["method"], "trial": r["trial"], "seed": r["seed"],
                   "val_macro_f1": r["val_macro_f1"], "seconds": r["seconds"]})
    rc = pd.DataFrame(rc, columns=["method", "trial", "seed", "val_macro_f1", "seconds"])
    seed0 = df[df.trial.isin(rc.trial)][["method", "trial", "val_macro_f1", "seconds"]].assign(seed=0)
    allr = pd.concat([seed0, rc], ignore_index=True)
    summ = (allr.groupby(["method", "trial"]).val_macro_f1.agg(["mean", "std", "count"])
            .reset_index().sort_values(["method", "mean"], ascending=[True, False]))
    summ.to_csv(res / "recheck_summary.csv", index=False)
    best, info = {}, {}
    for m in TUNED:
        d = df[(df.method == m) & df.val_macro_f1.notna()]
        sm = summ[(summ.method == m) & (summ["count"] == 3)]
        if len(sm):
            t = sm.iloc[0]
            trial, score, rule = t.trial, float(t["mean"]), "best mean of seeds 0-2 among the top 3"
        else:
            b = d.loc[d.val_macro_f1.idxmax()]
            trial, score, rule = b.trial, float(b.val_macro_f1), "best seed-0 trial"
        keys = json.loads((res / "tuning" / f"{trial}.json").read_text())["config"]
        best[m] = keys
        info[m] = {"trial": trial, "rule": rule, "val_macro_f1": score,
                   "seed0_best_trial": d.loc[d.val_macro_f1.idxmax()].trial,
                   "n_trials": int(len(d)), "n_failed": int((df.method == m).sum() - len(d)),
                   "total_seconds": float(df[df.method == m].seconds.fillna(0).sum()
                                          + rc[rc.method == m].seconds.sum())}
        print(f"{m}: frozen {trial} ({rule}) val macro-F1 {score:.4f} {keys}")
    (res / "frozen_config.json").write_text(json.dumps({"best": best, "info": info}, indent=2))
    print("ALL DONE")


if __name__ == "__main__":
    main()
