"""Tables and figures from the saved final runs (reads results/final, never the raw February file).

Outputs in results/analysis/ and figures/:
  main_results.csv           mean ± sd over seeds, seed-averaged cluster-bootstrap 95 % CI
  per_class_f1.csv           F1 per class (mean over seeds)
  h1_test.json               S3 - S2: paired seed differences, exact Wilcoxon, bootstrap CI, FAR change
  ablations.csv              each variant - S2 (paired by seed and by bootstrap draw)
  h2_seen_unseen.csv         macro-F1 on February rows seen / not seen in January
  h3_ttl.csv                 drop from removing TTL features: January validation vs February
  w3_gap.csv                 random-split vs group-split validation score vs February score
  class_shares.csv           predicted vs true class shares on February
  error_breakdown.csv        error rate on rows with conflicting labels vs the rest
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import CLASSES, load_config  # noqa: E402
from stats import ci, cluster_bootstrap, confusion, scores, wilcoxon_exact  # noqa: E402

def subset_macro_f1(y, yp, mask):
    """Macro-F1 over the classes that occur in the subset (absent classes would count as 0)."""
    if not mask.any():
        return float("nan")
    from sklearn.metrics import f1_score
    return float(f1_score(y[mask], yp[mask], average="macro", labels=np.unique(y[mask]), zero_division=0))


NN = ["S1", "S2", "S2+I1", "S2+I2", "S3", "S3-noTTL"]
B = 1000


def main():
    cfg = load_config()
    res = Path(cfg["paths"]["results_dir"])
    fin, an, fig = res / "final", res / "analysis", Path(cfg["paths"]["figures_dir"])
    if "--dry-run" in sys.argv:
        fin, an, fig = res / "dryrun/final", res / "dryrun/analysis", res / "dryrun/figures"
    an.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)
    runs = pd.DataFrame([json.loads(l) for l in (fin / "runs.jsonl").read_text().splitlines()])
    meta = np.load(fin / "eval_meta.npz")
    y, cluster, seen, mixed = meta["y"], meta["cluster"], meta["seen"], meta["mixed"]
    seeds = sorted(runs[runs.variant == "S2"].seed.unique())
    variants = [v for v in NN if v in set(runs.variant)]
    preds = {(v, s): np.load(fin / f"pred_{v}_s{s}.npz")["feb"] for v in variants for s in seeds
             if (fin / f"pred_{v}_s{s}.npz").exists()}
    print(f"[analyze] {len(preds)} runs, seeds {seeds}", flush=True)

    # ---- point scores per run
    rows = []
    for (v, s), yp in preds.items():
        sc = scores(y, yp)
        rows.append({"variant": v, "seed": s, **{k: sc[k] for k in ["macro_f1", "weighted_f1", "accuracy", "DR", "FAR"]},
                     **{f"f1_{c}": f for c, f in zip(CLASSES, sc["per_class_f1"])},
                     "macro_f1_seen": subset_macro_f1(y, yp, seen),
                     "macro_f1_unseen": subset_macro_f1(y, yp, ~seen),
                     "err_mixed": float((yp[mixed] != y[mixed]).mean()) if mixed.any() else np.nan,
                     "err_unique": float((yp[~mixed] != y[~mixed]).mean())})
    per_run = pd.DataFrame(rows).merge(runs[["variant", "seed", "val_macro_f1"]], on=["variant", "seed"], how="left")
    per_run.to_csv(an / "per_run.csv", index=False)

    # ---- baselines
    base = runs[runs.variant.str.startswith("S0") | (runs.variant == "S1-DT-binary")]
    base.drop(columns=[c for c in ["history"] if c in base], errors="ignore").to_csv(an / "baselines.csv", index=False)

    # ---- cluster bootstrap: every run on the same draws; seed-averaged per variant
    print("[analyze] cluster bootstrap ...", flush=True)
    bs = cluster_bootstrap(y, {f"{v}|{s}": p for (v, s), p in preds.items()}, cluster, B=B, seed=0)
    avg = {v: np.mean([bs[f"{v}|{s}"] for s in seeds if f"{v}|{s}" in bs], axis=0) for v in variants}

    g = per_run.groupby("variant")
    main = pd.DataFrame({
        "macro_f1_mean": g.macro_f1.mean(), "macro_f1_sd": g.macro_f1.std(ddof=1),
        "weighted_f1_mean": g.weighted_f1.mean(), "accuracy_mean": g.accuracy.mean(),
        "DR_mean": g.DR.mean(), "FAR_mean": g.FAR.mean(), "FAR_sd": g.FAR.std(ddof=1),
        "val_macro_f1_mean": g.val_macro_f1.mean(), "n_seeds": g.seed.count()}).reindex(variants)
    main["boot_ci_low"] = [ci(avg[v])[0] for v in variants]
    main["boot_ci_high"] = [ci(avg[v])[1] for v in variants]
    main.round(4).to_csv(an / "main_results.csv")
    print(main.round(4).to_string(), flush=True)

    pc = g[[f"f1_{c}" for c in CLASSES]].mean().reindex(variants)
    pc.columns = CLASSES
    pc.round(4).to_csv(an / "per_class_f1.csv")

    # ---- H1 and ablations vs S2 (paired by seed and by bootstrap draw)
    out_abl = []
    for v in [x for x in variants if x != "S2"]:
        a = per_run[per_run.variant == v].set_index("seed")
        b = per_run[per_run.variant == "S2"].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        d = (a.loc[common, "macro_f1"] - b.loc[common, "macro_f1"]).to_numpy()
        dfar = (a.loc[common, "FAR"] - b.loc[common, "FAR"]).to_numpy()
        w = wilcoxon_exact(d)
        diff_boot = avg[v] - avg["S2"]
        lo, hi = ci(diff_boot)
        out_abl.append({"variant": v, "mean_diff_macro_f1": d.mean(), "sd_diff": d.std(ddof=1),
                        "seeds_better": int((d > 0).sum()), "n_seeds": len(d), "wilcoxon_W_plus": w["W_plus"],
                        "wilcoxon_p": w["p"], "boot_ci_low": lo, "boot_ci_high": hi,
                        "mean_diff_FAR_pp": 100 * dfar.mean()})
    abl = pd.DataFrame(out_abl)
    abl.round(5).to_csv(an / "ablations.csv", index=False)
    h1 = abl[abl.variant == "S3"].iloc[0].to_dict()
    h1["H1_supported"] = bool(h1["mean_diff_macro_f1"] >= 0.02 and h1["boot_ci_low"] > 0
                              and h1["wilcoxon_p"] < 0.05 and h1["mean_diff_FAR_pp"] <= 1.0)
    h1["rule"] = "gain >= 0.02 macro-F1, bootstrap CI of difference above 0, Wilcoxon p < 0.05, FAR +<= 1 pp"
    (an / "h1_test.json").write_text(json.dumps(h1, indent=2, default=float))
    print(abl.round(4).to_string(), flush=True)

    # ---- H2 seen/unseen
    h2 = g[["macro_f1_seen", "macro_f1_unseen"]].mean().reindex(variants)
    h2["share_seen_rows"] = seen.mean()
    h2.round(4).to_csv(an / "h2_seen_unseen.csv")

    # ---- H3 TTL: S3 vs S3-noTTL drop on January validation and on February
    if "S3-noTTL" in variants:
        h3 = pd.DataFrame({"jan_val_drop": [main.loc["S3", "val_macro_f1_mean"] - main.loc["S3-noTTL", "val_macro_f1_mean"]],
                           "feb_drop": [main.loc["S3", "macro_f1_mean"] - main.loc["S3-noTTL", "macro_f1_mean"]]})
        h3["H3_supported"] = h3.jan_val_drop > h3.feb_drop
        h3.round(4).to_csv(an / "h3_ttl.csv", index=False)

    # ---- W3: random split vs group split vs February
    rs = runs[runs.variant.str.endswith("-randomsplit")]
    if len(rs):
        w3 = []
        for v in ["S2", "S3"]:
            r = rs[rs.variant == f"{v}-randomsplit"]
            w3.append({"variant": v, "random_split_val": r.val_macro_f1.mean(),
                       "random_split_feb": r.feb_macro_f1.mean(),
                       "group_split_val": main.loc[v, "val_macro_f1_mean"], "feb": main.loc[v, "macro_f1_mean"]})
        w3 = pd.DataFrame(w3)
        w3["gap_random"] = w3.random_split_val - w3.random_split_feb
        w3["gap_group"] = w3.group_split_val - w3.feb
        w3.round(4).to_csv(an / "w3_gap.csv", index=False)

    # ---- class shares on February
    sh = pd.DataFrame({"true": np.bincount(y, minlength=10) / len(y)}, index=CLASSES)
    for v in ["S2", "S3"]:
        sh[f"pred_{v}"] = np.mean([np.bincount(preds[(v, s)], minlength=10) / len(y) for s in seeds], axis=0)
    sh.round(5).to_csv(an / "class_shares.csv")
    per_run.groupby("variant")[["err_mixed", "err_unique"]].mean().reindex(variants).round(4).to_csv(an / "error_breakdown.csv")
    pd.Series({"feb_rows": len(y), "share_seen": float(seen.mean()), "share_mixed": float(mixed.mean()),
               "clusters": int(cluster.max() + 1)}).to_csv(an / "test_set_facts.csv")

    figures(per_run, main, pc, preds, y, seeds, runs, variants, fig, avg)
    print("ALL DONE", flush=True)


def figures(per_run, main, pc, preds, y, seeds, runs, variants, fig, avg):
    col = {"S1": "#8d99ae", "S2": "#2a6f97", "S2+I1": "#61a5c2", "S2+I2": "#a9d6e5", "S3": "#e09f3e", "S3-noTTL": "#9e2a2b"}
    # 1. macro-F1 per variant: seeds as dots, bootstrap CI as bars
    f, ax = plt.subplots(figsize=(7, 3.6))
    for i, v in enumerate(variants):
        vals = per_run[per_run.variant == v].macro_f1
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, s=12, color=col[v], zorder=3)
        lo, hi = main.loc[v, "boot_ci_low"], main.loc[v, "boot_ci_high"]
        ax.errorbar(i + 0.25, main.loc[v, "macro_f1_mean"], yerr=[[main.loc[v, "macro_f1_mean"] - lo], [hi - main.loc[v, "macro_f1_mean"]]],
                    fmt="s", color="black", ms=4, capsize=3)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants)
    ax.set_ylabel("February macro-F1")
    ax.set_title("February macro-F1: seeds (dots), mean and 95 % bootstrap CI (squares)", fontsize=10)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    f.tight_layout()
    f.savefig(fig / "fig_main_macro_f1.png", dpi=200)
    plt.close(f)

    # 2. per-class F1 heat table
    f, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(pc.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels(variants)
    for i in range(len(variants)):
        for j in range(10):
            v = pc.to_numpy()[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
    f.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("February F1 per class (mean over seeds)")
    f.tight_layout()
    f.savefig(fig / "fig_per_class_f1.png", dpi=200)
    plt.close(f)

    # 3. confusion matrices S2 vs S3 (summed over seeds, row-normalised)
    f, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, v in zip(axs, ["S2", "S3"]):
        cm = sum(confusion(y, preds[(v, s)]) for s in seeds).astype(float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[i, j] > 0.6 else "black")
        ax.set_xticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(10))
        ax.set_yticklabels(CLASSES, fontsize=7)
        ax.set_title(f"{v}: February (rows sum to 1)")
        ax.set_xlabel("predicted")
    axs[0].set_ylabel("true")
    f.tight_layout()
    f.savefig(fig / "fig_confusion_s2_s3.png", dpi=200)
    plt.close(f)

    # 4. learning curves (seed 0)
    f, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for v in variants:
        r = runs[(runs.variant == v) & (runs.seed == 0)]
        if not len(r) or not isinstance(r.iloc[0].get("history"), list):
            continue
        h = pd.DataFrame(r.iloc[0]["history"])
        axs[0].plot(h.epoch, h.val_ce, label=v, color=col[v])
        axs[1].plot(h.epoch, h.val_macro_f1, label=v, color=col[v])
    axs[0].set_ylabel("validation cross-entropy (January)")
    axs[1].set_ylabel("validation macro-F1 (January)")
    for ax in axs:
        ax.set_xlabel("epoch")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axs[1].legend(frameon=False, fontsize=7)
    f.tight_layout()
    f.savefig(fig / "fig_learning_curves.png", dpi=200)
    plt.close(f)

    # 5. validation vs hold-out
    f, ax = plt.subplots(figsize=(5, 4))
    for v in variants:
        d = per_run[per_run.variant == v]
        ax.scatter(d.val_macro_f1, d.macro_f1, s=14, color=col[v], label=v)
    lim = [min(per_run.macro_f1.min(), per_run.val_macro_f1.min()) - 0.02, max(per_run.macro_f1.max(), per_run.val_macro_f1.max()) + 0.02]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("January validation macro-F1")
    ax.set_ylabel("February macro-F1")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Validation vs February (each dot = one seed)")
    f.tight_layout()
    f.savefig(fig / "fig_val_vs_february.png", dpi=200)
    plt.close(f)


if __name__ == "__main__":
    main()
