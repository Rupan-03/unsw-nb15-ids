"""Everything that is fitted once on the January development data (CPU work, runs locally).

1. Train/validation split of January: fold 0 of StratifiedGroupKFold(5, shuffle, seed 42),
   group = identical feature rows -> 80 % train, 20 % validation.
2. S1 feature selection: XGBoost importance, top 19 (train part only).
3. S2/S3 feature selection: IGRF-RFE on the merged train part (majority labels). For speed the
   RFE uses all attack rows + a random 50,000 Normal rows (see CHANGES.md).
Outputs: ../data/dev/split.parquet, results/features.json, results/prepare_log.txt
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, TTL_COLS, load_config, row_keys  # noqa: E402
from dedup import majority_label, merge  # noqa: E402
from features import igrf_rfe, xgb_select  # noqa: E402

N_NORMAL_RFE = 50_000


def main():
    t0 = time.time()
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])
    logf = open(res / "prepare_log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = pd.read_parquet(cfg["paths"]["dev_file"])
    keys = row_keys(dev)
    log(f"[prep] January rows {len(dev):,}, distinct feature rows {len(np.unique(keys)):,}")

    sp = Path(cfg["paths"]["data_dir"]) / "dev" / "split.parquet"
    if sp.exists():
        part = pd.read_parquet(sp).part.to_numpy()
        log("[prep] reusing saved train/validation split")
    else:
        sg = StratifiedGroupKFold(n_splits=cfg["cv"]["outer_splits"], shuffle=True,
                                  random_state=cfg["cv"]["outer_seed"])
        _, va = next(sg.split(np.zeros(len(dev)), dev.y, keys))
        part = np.full(len(dev), "train", dtype=object)
        part[va] = "val"
        pd.DataFrame({"key": keys, "part": part}).to_parquet(sp, index=False)
        log(f"[prep] group split done ({time.time() - t0:.0f}s)")
    tr, va = dev[part == "train"], dev[part == "val"]
    shares = pd.DataFrame({"train": tr.attack_cat.value_counts(), "val": va.attack_cat.value_counts()})
    shares.to_csv(res / "split_class_counts.csv")
    log("[prep] class counts train/val:\n" + shares.to_string())
    assert not (set(keys[part == "train"]) & set(keys[part == "val"])), "group leak"

    out = {"split": {"train": int(len(tr)), "val": int(len(va))}}

    s1, imp = xgb_select(tr, k=19, seed=0, log=log)
    out["S1_xgb_top19"] = s1
    out["S1_xgb_importance"] = imp.round(6).to_dict()

    uniq, counts, m = merge(tr)
    ymaj = majority_label(counts, counts.sum(0))
    rng = np.random.default_rng(0)
    normal = np.flatnonzero(ymaj == 0)
    keep = np.concatenate([np.flatnonzero(ymaj != 0),
                           rng.choice(normal, size=min(N_NORMAL_RFE, len(normal)), replace=False)])
    keep.sort()
    log(f"[prep] merged train rows {len(uniq):,}; RFE sample {len(keep):,} "
        f"({(ymaj[keep] != 0).sum():,} attack + {(ymaj[keep] == 0).sum():,} normal)")
    r = igrf_rfe(uniq.iloc[keep].reset_index(drop=True), ymaj[keep], log=log)
    out["S2_igrf_rfe"] = r["features"]
    out["S2_igrf_details"] = {k: v for k, v in r.items() if k != "features"}
    out["S3_noTTL"] = [f for f in r["features"] if f not in TTL_COLS]
    out["classes"] = CLASSES
    out["seconds"] = round(time.time() - t0, 1)
    (res / "features.json").write_text(json.dumps(out, indent=2, default=float))
    log(f"[prep] S1 ({len(s1)}): {s1}")
    log(f"[prep] S2/S3 ({len(r['features'])}): {r['features']}")
    log(f"ALL DONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
