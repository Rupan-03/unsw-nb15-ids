"""Audit of the full UNSW-NB15 CSV files (UNSW-NB15_1..4.csv, no header row).

Usage: python -I audit_full_csv.py <CSV Files dir> <out_dir>
Checks: record counts, label cleaning, capture-day composition (from Stime), duplicates,
and how TTL values relate to labels per capture day.
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
R, F = os.path.join(out, "results"), os.path.join(out, "figures")
names = pd.read_csv(os.path.join(src, "NUSW-NB15_features.csv"), encoding="latin-1")["Name"].str.strip().str.lower().tolist()
frames = []
for i in range(1, 5):
    d = pd.read_csv(os.path.join(src, f"UNSW-NB15_{i}.csv"), header=None, names=names, low_memory=False, encoding="latin-1")
    d["file"] = i; frames.append(d)
df = pd.concat(frames, ignore_index=True)
s = {"n_records": len(df), "records_per_file": df.file.value_counts().sort_index().to_dict()}

raw_cats = df["attack_cat"].fillna("<blank>").astype(str)
s["raw_attack_cat_spellings"] = sorted(raw_cats.unique().tolist())
cat = raw_cats.str.strip().replace({"<blank>": "Normal", "Backdoors": "Backdoor"})
df["attack_cat_clean"] = cat
s["label_vs_cat_inconsistent"] = int(((df.label == 0) != (cat == "Normal")).sum())
s["class_counts_full"] = cat.value_counts().to_dict()

# Capture session from the UTC start time (the two simulations are ~4 weeks apart; a calendar-day split
# in local time wrongly cuts the January session in two, so sessions are defined by month).
t = pd.to_datetime(df.stime, unit="s", utc=True)
df["day"] = np.where(t < pd.Timestamp("2015-02-01", tz="UTC"), "Session 1 (Jan 2015)", "Session 2 (Feb 2015)")
s["session_time_range_utc"] = {k: [str(g.min()), str(g.max())] for k, g in t.groupby(df["day"])}
s["attack_share_per_session"] = df.groupby("day").label.mean().round(4).to_dict()
s["records_per_session"] = df.day.value_counts().sort_index().to_dict()
s["files_per_session"] = df.groupby("day").file.unique().apply(list).to_dict()
day_cls = pd.crosstab(df.attack_cat_clean, df.day)
day_cls.to_csv(f"{R}/full_class_by_day.csv")

feat_cols = [c for c in names if c not in ["attack_cat", "label"]]
s["full_exact_dup_rows"] = int(df.duplicated(subset=feat_cols + ["attack_cat_clean"]).sum())
nid = [c for c in feat_cols if c not in ["srcip", "sport", "dstip", "dsport", "stime", "ltime"]]
s["full_dup_rows_without_ids_time"] = int(df.duplicated(subset=nid + ["attack_cat_clean"]).sum())
s["full_dup_pct_without_ids_time"] = 100 * s["full_dup_rows_without_ids_time"] / len(df)

# Source IPs: are attack records produced by a small set of hosts?
s["attack_src_hosts"] = int(df.loc[df.label == 1, "srcip"].nunique())
s["normal_src_hosts"] = int(df.loc[df.label == 0, "srcip"].nunique())
top = df.loc[df.label == 1, "srcip"].value_counts(normalize=True).head(5)
s["top5_attack_srcip_share"] = top.round(4).to_dict()
s["attack_share_from_175_45_176"] = float(df.loc[df.label == 1, "srcip"].astype(str).str.startswith("175.45.176.").mean())

ttl = pd.crosstab([df.day, df.sttl], df.label)
ttl = ttl[ttl.sum(axis=1) > 1000]
ttl.to_csv(f"{R}/full_sttl_label_by_day.csv")

fig, ax = plt.subplots(figsize=(8, 4.2))
d = day_cls.drop(index="Normal")
d = d.loc[d.sum(axis=1).sort_values(ascending=False).index]
x = np.arange(len(d)); w = 0.4
cols = d.columns.tolist()
ax.bar(x - w/2, d[cols[0]], w, label=cols[0], color="#2a6f97")
ax.bar(x + w/2, d[cols[1]], w, label=cols[1], color="#e09f3e")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(d.index, rotation=35, ha="right")
ax.set_ylabel("records (log)"); ax.legend(frameon=False); ax.set_title("Attack records per capture session (full CSV files)")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(f"{F}/fig4_capture_days.png", dpi=200); plt.close(fig)

with open(f"{R}/full_audit_summary.json", "w") as fh:
    json.dump(s, fh, indent=2, default=str)
print(json.dumps(s, indent=2, default=str))
