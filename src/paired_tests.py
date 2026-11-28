#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
paired_tests.py  --  direct paired comparison of scRED against each other method
(item #12). Answers the legitimate statistical point that "scRED significant,
others not" does NOT establish the methods differ.

It reads the per-context results already produced by de_comparison.py
(step1_2_method_comparison_percontext.csv, or the legacy de_comparison_percontext.csv),
takes the per-context disease-specific gap (real_mean - neg_mean) at N = 250 for the
nine NEURONAL contexts, and runs a paired Wilcoxon signed-rank test of
    gap(scRED)  vs  gap(method)
for each of: converged MLP, Wilcoxon, pseudobulk DESeq2, differential variability.
It reports the mean gap difference, the matched-pairs rank-biserial effect size,
the raw p, and the Holm-adjusted p across the four comparisons.

It does NOT pre-write a conclusion: the wording to use is printed from the result.

RUN  (in F:\Norah\GeneGCN, venv active):
  python paired_tests.py
Paste step12_paired_tests.csv back.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

DEPTH = 250
NEURONAL = {"L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST", "IN-SV2C", "IN-VIP", "Neu-mat"}
CANDIDATES = ["step1_2_method_comparison_percontext.csv", "de_comparison_percontext.csv"]

path = next((p for p in CANDIDATES if os.path.exists(p)), None)
if path is None:
    sys.exit("No per-context file found (" + " or ".join(CANDIDATES) + ").")
print(f"[read] {path}")
df = pd.read_csv(path)
df = df[(df.depth == DEPTH) & (df.context.isin(NEURONAL))].copy()
df["gap"] = df["real_mean"] - df["neg_mean"]

# wide: one row per context, one column per method's gap
wide = df.pivot_table(index="context", columns="method", values="gap")
methods = [m for m in ["mlp", "wilcoxon", "pseudobulk", "diffvar"] if m in wide.columns]
if "scred" not in wide.columns:
    sys.exit("scred not in file; cannot compare.")

def rank_biserial(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().values
    wp, wn = r[d > 0].sum(), r[d < 0].sum()
    return (wp - wn) / (wp + wn)

rows, pvals = [], []
for m in methods:
    sub = wide[["scred", m]].dropna()
    a, b = sub["scred"].values, sub[m].values
    try:
        stat, p = wilcoxon(a, b)
    except Exception as e:
        stat, p = np.nan, np.nan
    rows.append(dict(comparison=f"scRED vs {m}", n=len(sub),
                     mean_gap_scRED=round(a.mean(), 3), mean_gap_other=round(b.mean(), 3),
                     mean_diff=round((a - b).mean(), 3),
                     rank_biserial=round(rank_biserial(a, b), 3),
                     wins_scRED=int((a > b).sum()), W=stat, p_raw=p))
    pvals.append(p)

res = pd.DataFrame(rows)
ok = res["p_raw"].notna()
res["p_holm"] = np.nan
if ok.any():
    res.loc[ok, "p_holm"] = multipletests(res.loc[ok, "p_raw"].values, method="holm")[1]
res.to_csv("step12_paired_tests.csv", index=False)
print("\n", res.to_string(index=False))
print("\n[write] step12_paired_tests.csv")

# print the sentence to use, chosen from the MLP result (the key comparison)
mlp = res[res.comparison == "scRED vs mlp"]
if len(mlp):
    r = mlp.iloc[0]; p = r["p_holm"]
    print("\n--- wording to paste (scRED vs converged MLP) ---")
    if pd.notna(p) and p < 0.05:
        print(f"scRED's disease-associated residual was significantly larger than the converged "
              f"MLP's across the nine neuronal contexts (paired Wilcoxon signed-rank, "
              f"Holm-adjusted p = {p:.3f}; mean gap {r['mean_gap_scRED']} vs {r['mean_gap_other']}).")
    else:
        print(f"scRED's residual was numerically larger than the converged MLP's in "
              f"{int(r['wins_scRED'])} of {int(r['n'])} neuronal contexts (mean gap "
              f"{r['mean_gap_scRED']} vs {r['mean_gap_other']}), but the per-context paired "
              f"difference did not reach significance after Holm correction "
              f"(p = {p:.3f}). We therefore report the difference descriptively, not as a formal "
              f"superiority claim.")
