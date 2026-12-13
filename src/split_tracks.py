"""Track A split: January session -> development data, February session -> locked hold-out.

Writes ../data/dev/january.parquet and ../data/holdout/february.parquet, makes the hold-out
read-only, and records counts and fingerprints in results/split_summary.json.
Nothing is computed from February rows except their count and the output file hash.
"""
import json
import os
import stat
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_config, load_full, sha256  # noqa: E402


def main():
    t0 = time.time()
    cfg = load_config()
    csv_dir = cfg["paths"]["csv_dir"]
    print("[split] checking input fingerprints ...", flush=True)
    for name in ["UNSW-NB15_1.csv", "UNSW-NB15_2.csv", "UNSW-NB15_3.csv", "UNSW-NB15_4.csv",
                 "NUSW-NB15_features.csv"]:
        got = sha256(os.path.join(csv_dir, name))
        assert got == cfg["sha256"][name], f"hash mismatch for {name}"
        print(f"  ok {name}", flush=True)

    print("[split] loading full CSV files ...", flush=True)
    df, info = load_full(csv_dir)
    print(f"  {info['n_records']:,} records loaded in {time.time() - t0:.0f}s", flush=True)
    assert info["label_mismatch"] == 0

    dev = df[df.session == 1].drop(columns=["session", "stime"]).reset_index(drop=True)
    hold = df[df.session == 2].drop(columns=["session", "stime"]).reset_index(drop=True)

    dev_path = Path(cfg["paths"]["dev_file"])
    hold_dir = Path(cfg["evaluate"]["holdout_dir"])
    hold_path = Path(cfg["evaluate"]["holdout_file"])
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    if hold_dir.exists():  # allow a clean re-run
        os.chmod(hold_dir, 0o755)
        if hold_path.exists():
            os.chmod(hold_path, 0o644)
    hold_dir.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(dev_path, index=False)
    hold.to_parquet(hold_path, index=False)
    os.chmod(hold_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0o444
    os.chmod(hold_dir, 0o555)

    summary = {
        "n_total": info["n_records"],
        "n_dev_january": len(dev),
        "n_holdout_february": len(hold),
        "nan_filled_with_zero": info["nan_filled"],
        "dev_class_counts": dev.attack_cat.value_counts().to_dict(),
        "dev_file_sha256": sha256(dev_path),
        "holdout_file_sha256": sha256(hold_path),
        "seconds": round(time.time() - t0, 1),
    }
    out = Path(cfg["paths"]["results_dir"]) / "split_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
