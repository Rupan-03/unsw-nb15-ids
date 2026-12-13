"""Dataset audit of the official UNSW-NB15 training/testing partition.

Usage:  python -I audit_official_split.py <dir with UNSW_NB15_training-set.csv> <out_dir>
Outputs CSV tables to <out_dir>/results and PNG figures to <out_dir>/figures.
Everything here is exploratory: no model selection is done on the test file.
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix

SEED = 42
data_dir, out = sys.argv[1], sys.argv[2]
R, F = os.path.join(out, "results"), os.path.join(out, "figures")
os.makedirs(R, exist_ok=True); os.makedirs(F, exist_ok=True)
summary = {}

def load(name):
    df = pd.read_csv(os.path.join(data_dir, name))
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    return df

tr, te = load("UNSW_NB15_training-set.csv"), load("UNSW_NB15_testing-set.csv")
CAT = ["proto", "service", "state"]
TARGETS = ["attack_cat", "label"]
FEATS = [c for c in tr.columns if c not in ["id"] + TARGETS]
NUM = [c for c in FEATS if c not in CAT]
summary["shape_train"], summary["shape_test"] = tr.shape, te.shape
summary["n_features"], summary["n_numeric"] = len(FEATS), len(NUM)
summary["missing_train"], summary["missing_test"] = int(tr.isna().sum().sum()), int(te.isna().sum().sum())

# ---------- 1. class distribution ----------
cls = pd.DataFrame({"train_n": tr.attack_cat.value_counts(), "test_n": te.attack_cat.value_counts()}).fillna(0).astype(int)
cls["train_pct"] = 100 * cls.train_n / cls.train_n.sum()
cls["test_pct"] = 100 * cls.test_n / cls.test_n.sum()
cls = cls.sort_values("train_n", ascending=False)
cls.to_csv(f"{R}/class_distribution.csv")
summary["imbalance_ratio_train"] = float(cls.train_n.max() / cls.train_n.min())
summary["attack_share_train"] = float(tr.label.mean()); summary["attack_share_test"] = float(te.label.mean())

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(cls)); w = 0.4
ax.bar(x - w/2, cls.train_pct, w, label="Training file", color="#2a6f97")
ax.bar(x + w/2, cls.test_pct, w, label="Testing file", color="#e09f3e")
ax.set_xticks(x); ax.set_xticklabels(cls.index, rotation=35, ha="right")
ax.set_ylabel("Share of records (%)"); ax.set_yscale("log"); ax.legend(frameon=False)
ax.set_title("Class shares in the official partition (log scale)")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{F}/fig1_class_distribution.png", dpi=200); plt.close(fig)

# ---------- 2. unseen categorical values ----------
unseen = {c: sorted(set(te[c]) - set(tr[c])) for c in CAT}
unseen_rows = {c: int(te[c].isin(unseen[c]).sum()) for c in CAT}
summary["unseen_test_categories"] = unseen; summary["unseen_test_rows"] = unseen_rows
summary["n_categories_train"] = {c: int(tr[c].nunique()) for c in CAT}

# ---------- 3. duplicates & label conflicts ----------
def dup_stats(df, name):
    d_full = df.duplicated(subset=FEATS + ["attack_cat"]).sum()
    d_feat = df.duplicated(subset=FEATS).sum()
    g = df.groupby(FEATS, dropna=False)["attack_cat"].nunique()
    conflict_groups = int((g > 1).sum())
    conflict_rows = int(df.merge(g[g > 1].rename("k").reset_index(), on=FEATS, how="inner").shape[0])
    return {f"{name}_exact_dup_rows": int(d_full), f"{name}_exact_dup_pct": 100 * d_full / len(df),
            f"{name}_feature_dup_rows": int(d_feat),
            f"{name}_conflict_groups": conflict_groups, f"{name}_rows_in_conflict_groups": conflict_rows,
            f"{name}_rows_in_conflict_pct": 100 * conflict_rows / len(df)}
summary.update(dup_stats(tr, "train")); summary.update(dup_stats(te, "test"))

# duplicates by class (train)
dup_mask = tr.duplicated(subset=FEATS + ["attack_cat"], keep="first")
dup_by_class = (tr.assign(dup=dup_mask).groupby("attack_cat")["dup"].mean() * 100).rename("dup_pct_train")
uniq_by_class = tr.drop_duplicates(subset=FEATS + ["attack_cat"]).attack_cat.value_counts().rename("unique_train_n")
pd.concat([cls.train_n, uniq_by_class, dup_by_class], axis=1).to_csv(f"{R}/duplicates_by_class_train.csv")

# test rows whose full feature vector also appears in train
trkeys = set(map(tuple, tr[FEATS].astype(str).values))
in_train = np.array([tuple(r) in trkeys for r in te[FEATS].astype(str).values])
summary["test_rows_seen_in_train"] = int(in_train.sum()); summary["test_rows_seen_in_train_pct"] = 100 * in_train.mean()
summary["test_seen_in_train_by_class_pct"] = (te.assign(s=in_train).groupby("attack_cat")["s"].mean() * 100).round(1).to_dict()

# label-conflict detail: which classes collide
g = tr.groupby(FEATS, dropna=False)["attack_cat"].agg(lambda s: "|".join(sorted(set(s))))
pairs = g[g.str.contains(r"\|")].value_counts().head(10)
pairs.to_csv(f"{R}/label_conflict_combinations_train.csv")

# ---------- 4. train/test distribution shift ----------
ks = pd.DataFrame([(c, *ks_2samp(tr[c], te[c])) for c in NUM], columns=["feature", "ks_stat", "p_value"]).sort_values("ks_stat", ascending=False)
ks.to_csv(f"{R}/ks_train_vs_test.csv", index=False)
# within-class shift for Normal records only (removes the class-mix effect)
ksn = pd.DataFrame([(c, ks_2samp(tr.loc[tr.label == 0, c], te.loc[te.label == 0, c])[0]) for c in NUM], columns=["feature", "ks_normal_only"]).sort_values("ks_normal_only", ascending=False)
ksn.to_csv(f"{R}/ks_train_vs_test_normal_only.csv", index=False)

def encode(df, ref):
    X = df[FEATS].copy()
    for c in CAT:
        cats = {v: i for i, v in enumerate(sorted(ref[c].unique()))}
        X[c] = X[c].map(cats).fillna(-1)
    return X

# adversarial validation: can a model tell training-file rows from testing-file rows?
both = pd.concat([tr.assign(_src=0), te.assign(_src=1)], ignore_index=True)
Xb = encode(both, both)
rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
p = cross_val_predict(rf, Xb, both._src, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
summary["adversarial_auc_all"] = float(roc_auc_score(both._src, p))
nb = both[both.label == 0]
pn = cross_val_predict(rf, encode(nb, both), nb._src, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
summary["adversarial_auc_normal_only"] = float(roc_auc_score(nb._src, pn))

# ---------- 5. single-feature shortcuts ----------
rows = []
for c in NUM:
    a = roc_auc_score(tr.label, tr[c]); rows.append((c, max(a, 1 - a)))
sf = pd.DataFrame(rows, columns=["feature", "single_feature_auc_train"]).sort_values("single_feature_auc_train", ascending=False)
sf.to_csv(f"{R}/single_feature_auc.csv", index=False)

# best one-threshold rule on sttl chosen on TRAIN, applied to TEST
best = None
for t in np.unique(tr.sttl):
    for sign in (1, -1):
        pred = (sign * tr.sttl >= sign * t).astype(int)
        acc = (pred == tr.label).mean()
        if best is None or acc > best[0]: best = (acc, t, sign)
acc_tr, t, sign = best
pred_te = (sign * te.sttl >= sign * t).astype(int)
summary["sttl_rule"] = {"threshold": int(t), "direction": ">=" if sign == 1 else "<=",
                         "train_acc": float(acc_tr), "test_acc": float((pred_te == te.label).mean())}
sttl_tab = pd.crosstab(tr.sttl, tr.attack_cat)
sttl_tab = sttl_tab.loc[sttl_tab.sum(1).sort_values(ascending=False).index[:8]]
sttl_tab.to_csv(f"{R}/sttl_by_class_train.csv")

fig, ax = plt.subplots(figsize=(8, 4))
top = sttl_tab.index.tolist()
norm = (pd.crosstab(tr.sttl, tr.label).loc[top].div(pd.crosstab(tr.sttl, tr.label).loc[top].sum(1), axis=0) * 100)
ax.bar([str(v) for v in top], norm[1], color="#c0392b", label="attack"); ax.bar([str(v) for v in top], norm[0], bottom=norm[1], color="#7f8c8d", label="normal")
ax2 = ax.twinx(); ax2.plot([str(v) for v in top], pd.crosstab(tr.sttl, tr.label).loc[top].sum(1), "ko-", ms=4); ax2.set_yscale("log"); ax2.set_ylabel("records (log, line)")
ax.set_xlabel("sttl value (8 most frequent)"); ax.set_ylabel("share within value (%)"); ax.legend(frameon=False, loc="lower left")
ax.set_title("Training file: label purity of each source TTL value")
fig.tight_layout(); fig.savefig(f"{F}/fig3_sttl_purity.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
k = ks.head(12)[::-1]
ax.barh(k.feature, k.ks_stat, color="#2a6f97", label="all records")
kn = ksn.set_index("feature").loc[k.feature, "ks_normal_only"]
ax.plot(kn.values, k.feature, "o", color="#e09f3e", label="Normal records only")
ax.set_xlabel("Kolmogorov-Smirnov statistic D (training vs testing file)"); ax.legend(frameon=False)
ax.set_title("Largest train/test distribution differences")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{F}/fig2_ks_shift.png", dpi=200); plt.close(fig)

# ---------- 6. preliminary evidence: validation estimate vs held-out estimate ----------
# A default random forest is used ONLY to show how optimistic random-CV can be; it is not a tuned result.
Xtr, Xte = encode(tr, tr), encode(te, tr)
res = {}
for target in ["label", "attack_cat"]:
    y = tr[target]; yt = te[target]
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    pcv = cross_val_predict(rf, Xtr, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    rf.fit(Xtr, y); pte = rf.predict(Xte)
    res[target] = {"cv_acc": accuracy_score(y, pcv), "test_acc": accuracy_score(yt, pte),
                   "cv_macroF1": f1_score(y, pcv, average="macro"), "test_macroF1": f1_score(yt, pte, average="macro")}
    if target == "attack_cat":
        labels = cls.index.tolist()
        per = pd.DataFrame({"cv_f1": f1_score(y, pcv, average=None, labels=labels),
                            "test_f1": f1_score(yt, pte, average=None, labels=labels)}, index=labels)
        per.to_csv(f"{R}/prelim_rf_per_class_f1.csv")
        cm = confusion_matrix(yt, pte, labels=labels, normalize="true")
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] >= 0.05: ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Preliminary RF, testing file (row-normalised)")
        fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(f"{F}/fig5_prelim_confusion.png", dpi=200); plt.close(fig)
summary["prelim_rf"] = res

with open(f"{R}/audit_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else list(o))
print(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else list(o)))
