"""Figure of all tuning trials (January validation only): seed-0 score of every trial per method,
and the 3-seed re-check of the top 3. Output: figures/fig_tuning.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_config  # noqa: E402


def main():
    cfg = load_config()
    res, figs = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
    t = pd.read_csv(res / "tuning_summary.csv")
    rc = pd.read_csv(res / "recheck_summary.csv")
    f, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, m in zip(axs, ["S1", "S2", "S3"]):
        d = t[t.method == m]
        ax.scatter(d.lr, d.val_macro_f1, s=18, c=d.batch_size.map({512: "#4C78A8", 1024: "#F58518",
                                                                    2048: "#54A24B"}), alpha=.8)
        r = rc[rc.method == m]
        for _, row in r.iterrows():
            lr = d[d.trial == row.trial].lr.iloc[0]
            ax.errorbar(lr, row["mean"], yerr=row["std"], fmt="s", color="black", ms=4, capsize=2)
        ax.set_xscale("log")
        ax.set_title(f"{m}: 30 trials (dots), top-3 mean of 3 seeds (squares)", fontsize=8)
        ax.set_xlabel("learning rate")
    axs[0].set_ylabel("January validation macro-F1")
    for b, c in [(512, "#4C78A8"), (1024, "#F58518"), (2048, "#54A24B")]:
        axs[2].scatter([], [], c=c, s=18, label=f"batch {b}")
    axs[2].legend(fontsize=7, loc="lower right")
    f.tight_layout()
    f.savefig(figs / "fig_tuning.png", dpi=200)
    print("ALL DONE")


if __name__ == "__main__":
    main()
