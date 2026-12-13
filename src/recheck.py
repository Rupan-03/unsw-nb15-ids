"""Re-check of the tuning winners (January data only).

The 30 trials per method were each trained once (seed 0); the January validation part has few
rare-class rows (5 Worms, 44 Shellcode), so one run can be lucky. The 3 best trials per method are
trained again with seeds 1 and 2; select_config.py then picks the trial with the best mean over
seeds 0-2. The same rule is applied to every tuned method.
Output: results/tuning/recheck/<trial>_s<seed>.json (finished runs are skipped on a re-run).
Usage: python -u src/recheck.py --method S2
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_config  # noqa: E402
from dedup import merge  # noqa: E402
from experiment import TUNED  # noqa: E402
from tune import load_dev, run_trial  # noqa: E402

TOP, SEEDS = 3, (1, 2)


def top_trials(res: Path, method: str, top: int = TOP) -> list[str]:
    rs = []
    for f in sorted((res / "tuning").glob(f"{method}_*.json")):
        r = json.loads(f.read_text())
        if "val_macro_f1" in r:
            rs.append((r["val_macro_f1"], f.stem))
    return [t for _, t in sorted(rs, reverse=True)[:top]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=TUNED, required=True)
    a = ap.parse_args()
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])
    out = res / "tuning" / "recheck"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr, va, feats = load_dev(cfg)
    merged = merge(tr)
    trials = top_trials(res, a.method)
    print(f"[recheck] {a.method}: top {TOP} trials {trials}", flush=True)
    for t in trials:
        c = json.loads((res / "tuning" / f"{t}.json").read_text())["config"]
        for s in SEEDS:
            f = out / f"{t}_s{s}.json"
            if f.exists():
                continue
            r = run_trial(a.method, c, tr, va, feats, merged, seed=s, tag=f"[{t} s{s}]")
            r["seed"], r["trial"] = s, t
            f.write_text(json.dumps(r, indent=1))
            print(f"[recheck] {t} seed {s}: val macro-F1 {r['val_macro_f1']:.4f}, "
                  f"{r['epochs_run']} epochs, {r['seconds']}s ({time.time() - t0:.0f}s)", flush=True)
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
