"""Checks made while answering the review (training file ONLY - the test file is not opened).

Usage: python -I check_review_points.py <dir with UNSW_NB15_training-set.csv> <out_dir>
1. StratifiedGroupKFold (k=5, groups = identical 42-feature vectors): class counts per fold,
   and a check that no group crosses folds.            (review point R1-M3)
2. Which numeric features get log1p: non-negative and sample skewness > 2 on the training file.
                                                          (review point R1-M7)
3. Loss normalisation: compares per-batch normalisation by sum of weights with a constant
   normaliser |B| * mean(s), and checks equivalence with plain cross-entropy at
   alpha=1, beta=0, gamma=0.                               (review point R2-M1)
"""
import sys, os, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import skew
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
data_dir, out = sys.argv[1], sys.argv[2]
R = os.path.join(out, "results"); os.makedirs(R, exist_ok=True)
tr = pd.read_csv(os.path.join(data_dir, "UNSW_NB15_training-set.csv"))
tr.columns = [c.strip().lstrip("\ufeff") for c in tr.columns]
tr["attack_cat"] = tr["attack_cat"].astype(str).str.strip()
CAT = ["proto", "service", "state"]
FEATS = [c for c in tr.columns if c not in ["id", "attack_cat", "label"]]
NUM = [c for c in FEATS if c not in CAT]
res = {}

# ---- 1. stratified group folds ----
key = tr[FEATS].astype(str).agg("|".join, axis=1)
groups = key.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
res["n_groups"] = int(groups.nunique())
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
fold = np.full(len(tr), -1)
for k, (_, va) in enumerate(sgkf.split(tr[FEATS], tr["attack_cat"], groups)):
    fold[va] = k
tab = pd.crosstab(tr["attack_cat"], fold)
tab.columns = [f"fold{k}" for k in tab.columns]
tab["overall_pct"] = 100 * tr["attack_cat"].value_counts(normalize=True)
for c in [c for c in tab.columns if c.startswith("fold")]:
    tab[c + "_pct"] = 100 * tab[c] / tab[c].sum()
tab.to_csv(f"{R}/stratified_group_folds.csv")
res["groups_crossing_folds"] = int((pd.Series(fold).groupby(groups.values).nunique() > 1).sum())
pct = tab[[c for c in tab.columns if c.endswith("_pct") and c.startswith("fold")]]
res["max_abs_class_share_deviation_pp"] = float((pct.sub(tab["overall_pct"], axis=0)).abs().max().max())
res["fold_sizes"] = pd.Series(fold).value_counts().sort_index().tolist()

# ---- 2. log1p rule ----
st = pd.DataFrame({"min": tr[NUM].min(), "max": tr[NUM].max(), "skew": tr[NUM].apply(lambda c: skew(c, bias=False))})
st["log1p"] = (st["min"] >= 0) & (st["skew"] > 2)
st.sort_values("skew", ascending=False).to_csv(f"{R}/log1p_rule.csv")
res["n_negative_min_features"] = int((st["min"] < 0).sum())
res["log1p_features"] = sorted(st.index[st["log1p"]].tolist())
res["no_log_features"] = sorted(st.index[~st["log1p"]].tolist())

# ---- 3. loss normalisation ----
rng = np.random.default_rng(SEED)
K = 10; classes = sorted(tr["attack_cat"].unique()); cidx = tr["attack_cat"].map({c: i for i, c in enumerate(classes)}).values
g_codes, g_index = pd.factorize(groups)
M = len(g_index)
logits = rng.normal(size=(M, K)); P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)  # one fixed prediction per unique vector
counts = np.zeros((M, K)); np.add.at(counts, (g_codes, cidx), 1)
m = counts.sum(1); q = counts / m[:, None]
ce_rows = -np.log(P[g_codes, cidx]).mean()                              # plain CE on all rows (unmerged)
ell = -(q * np.log(P)).sum(1)                                            # soft-label CE per unique vector
alpha = 1.0; s = m ** alpha
full_merged = (s * ell).sum() / s.sum()
res["equivalence_full_batch_abs_diff"] = float(abs(full_merged - ce_rows))
B = 256; nb = 4000
perm_batches = [rng.choice(M, B, replace=False) for _ in range(nb)]
ratio = np.array([(s[b] * ell[b]).sum() / s[b].sum() for b in perm_batches])
const = np.array([(s[b] * ell[b]).sum() / (B * s.mean()) for b in perm_batches])
res["batch_ratio_mean"] = float(ratio.mean()); res["batch_const_mean"] = float(const.mean())
res["target_full_objective"] = float(full_merged)
# share of the batch weight taken by the single largest group in each batch
res["median_share_of_largest_group_in_batch"] = float(np.median([s[b].max() / s[b].sum() for b in perm_batches]))
res["max_multiplicity"] = int(m.max())

with open(f"{R}/review_checks.json", "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=2)); print(tab.round(2).to_string())
