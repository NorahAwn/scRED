#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
sensitivity_sweep.py  --  scRED revision, Reviewer 1 comment 4 (+ comment 1)

Reviewer 1.4: "Several parameters were fixed (number of HVGs, number of PCA
components, number of nearest neighbours, weights of SFARI genes). How do these
values affect the final gene ranking?"
Reviewer 1.1: HVGs selected on controls may miss genes aberrant only in cases.

What this does
--------------
Varies ONE parameter at a time around the paper's default and measures, per
cell-type context, how much the scRED ranking and its SFARI enrichment change.
It reuses your own modules (model_per_celltype, sfari_scoring, cells_as_nodes)
and the paper's legacy scoring (raw / holdout 0 / mask 0), so every setting is
the real scRED method with one knob turned.

Parameters swept (default in brackets):
  * PCA components  N_PCS        : 30, [50], 100        (can.N_PCS)
  * kNN neighbours  K_NEIGHBORS  : 10, [15], 30         (can.K_NEIGHBORS)
  * HVG count       TOP_N_GENES  : 2000, [3000], 5000
  * HVG source                   : [controls], controls+patients   (R1.1)

SFARI weights do NOT enter here: the ranking is reconstruction-error based, so
the confidence weights only change the evaluation statistic, never the ranking.
Both unweighted and weighted enrichment are reported to show this.

For each setting, per context, scRED is trained on the control cells (seed 0) and
scores the patient cells -- the "final gene ranking" the reviewer refers to.
Each non-default setting is compared to the default:
  * fold_unw / fold_wt  : SFARI enrichment (unweighted / confidence-weighted) at k=250
  * jaccard_top250      : overlap of the top-250 genes with the default setting
  * spearman_absred     : rank correlation of |RED| with the default (shared genes)

Outputs (next to this script)
-----------------------------
  step3_sensitivity_sweep.csv      per setting x context (fold, jaccard, spearman, universe size)
  step3_sensitivity_summary.csv    per setting: neuronal/glial mean fold + mean stability vs default
  step3_sensitivity.log

RUN  (PowerShell, in F:\Norah\GeneGCN, venv active)
---------------------------------------------------
  python sensitivity_sweep.py --selfcheck     # 1 setting x 3 contexts, verify, then:
  python sensitivity_sweep.py > step3_sensitivity.log 2>&1
Paste step3_sensitivity_summary.csv back.
"""

import argparse, os
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy.stats import spearmanr

import model_per_celltype as mpc
import cells_as_nodes as can
from model_per_celltype import (
    data_normalize, attach_celltype_from_meta, load_meta,
    select_highly_variable_genes, _apply_gene_filter_adata,
    CONTROL_PATH, PATIENT_PATH, META_PATH, CELLTYPE_COL,
    HVG_METHOD, MIN_CELLS,
)
from sfari_scoring import load_sfari, universe_null, score_ranked

# paper's legacy scoring (identical to the neg-control / DE-comparison scripts)
can.SCORE_MODE = "raw"
can.HOLDOUT_FRAC = 0.0
can.MASK_RATE = 0.0

DONOR_COL = "individual"
mpc.DONOR_COL = DONOR_COL

CONTEXTS = ["L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST", "IN-SV2C",
            "IN-VIP", "Neu-mat", "Neu-NRGN-I", "Neu-NRGN-II", "AST-FB",
            "AST-PP", "Microglia", "Oligodendrocytes", "OPC", "Endothelial"]
NEURONAL = {"L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST", "IN-SV2C", "IN-VIP", "Neu-mat"}
GLIAL = {"AST-FB", "AST-PP", "Microglia", "Oligodendrocytes", "OPC", "Endothelial"}
def group_of(ct):
    return "Neuronal" if ct in NEURONAL else "Glial" if ct in GLIAL else "NRGN"

DEPTH = 250

# default = the paper's configuration
DEFAULT = dict(n_pcs=50, k=15, hvg=3000, source="controls")
# each variant turns exactly one knob
VARIANTS = [
    dict(DEFAULT, name="default"),
    dict(DEFAULT, name="PCA=30",   n_pcs=30),
    dict(DEFAULT, name="PCA=100",  n_pcs=100),
    dict(DEFAULT, name="k=10",     k=10),
    dict(DEFAULT, name="k=30",     k=30),
    dict(DEFAULT, name="HVG=2000", hvg=2000),
    dict(DEFAULT, name="HVG=5000", hvg=5000),
    dict(DEFAULT, name="HVGsource=union", source="controls+patients"),
]

LOG = []
def log(*a):
    m = " ".join(str(x) for x in a); print(m); LOG.append(m)

def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)

def build_universe(ctrl, pat, hvg, source):
    """Return (ctrl_hvg, pat_hvg, genes) for a given HVG count and selection source."""
    ctrl_f = _apply_gene_filter_adata(ctrl)
    pat_f = pat[:, list(ctrl_f.var_names)].copy()
    if source == "controls":
        ctrl_hvg, pat_hvg, _ = select_highly_variable_genes(hvg, ctrl_f, pat_f, method=HVG_METHOD)
    else:  # controls+patients union
        combined = ad.concat([ctrl_f, pat_f], join="inner")
        comb_hvg, _, _ = select_highly_variable_genes(hvg, combined, combined, method=HVG_METHOD)
        keep = list(comb_hvg.var_names)
        ctrl_hvg = ctrl_f[:, keep].copy()
        pat_hvg = pat_f[:, keep].copy()
    return ctrl_hvg, pat_hvg, [str(g) for g in ctrl_hvg.var_names]

def score_setting(ctrl, pat, v, sfari, sfari_w):
    """Run scRED once for this setting/context; return (fold_unw, fold_wt, ranked_top250, absred_map, uni_size)."""
    ctrl_hvg, pat_hvg, genes = build_universe(ctrl, pat, v["hvg"], v["source"])
    can.N_PCS = v["n_pcs"]; can.K_NEIGHBORS = v["k"]
    Xc = _dense(ctrl_hvg.X).astype(np.float32)
    Xp = _dense(pat_hvg.X).astype(np.float32)
    gene_names, abs_red, _, _ = can.cells_as_nodes_score(Xc, Xp, genes, seed=0)
    order = np.argsort(-np.asarray(abs_red))
    ranked = [str(gene_names[i]) for i in order]
    null = universe_null(genes, sfari, sfari_w, [DEPTH], seed=0)
    s = score_ranked(ranked, sfari, sfari_w, null, [DEPTH])[DEPTH]
    absred_map = {str(gene_names[i]): float(abs_red[i]) for i in range(len(gene_names))}
    return s["SFARI_pct_fold"], s["SFARI_wt_fold"], ranked[:DEPTH], absred_map, len(genes)

def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else np.nan

def run(selfcheck=False):
    sfari, sfari_w = load_sfari()
    log(f"SFARI genes loaded: {len(sfari)}")
    ctrl_full = data_normalize(sc.read_h5ad(CONTROL_PATH))
    pat_full = data_normalize(sc.read_h5ad(PATIENT_PATH))
    meta = load_meta(META_PATH)
    ctrl_full = attach_celltype_from_meta(ctrl_full, meta, "control")
    pat_full = attach_celltype_from_meta(pat_full, meta, "patient")
    log(f"[config] legacy scoring raw/0/0; default {DEFAULT}")

    variants = VARIANTS[:1] if selfcheck else VARIANTS
    contexts = CONTEXTS[:3] if selfcheck else CONTEXTS

    # store default rankings per context for stability comparison
    default_top, default_absred = {}, {}
    rows = []
    for v in variants:
        is_default = (v["name"] == "default")
        log(f"\n===== setting: {v['name']}  (pcs={v['n_pcs']} k={v['k']} hvg={v['hvg']} src={v['source']}) =====")
        for ct in contexts:
            ctrl = ctrl_full[ctrl_full.obs[CELLTYPE_COL] == ct].copy()
            pat = pat_full[pat_full.obs[CELLTYPE_COL] == ct].copy()
            if ctrl.n_obs < MIN_CELLS or pat.n_obs < MIN_CELLS:
                log(f"  {ct:16s} SKIP (too few cells)"); continue
            try:
                fu, fw, top, amap, usize = score_setting(ctrl, pat, v, sfari, sfari_w)
            except Exception as e:
                log(f"  {ct:16s} FAILED: {e}"); continue
            jac = spr = np.nan
            if is_default:
                default_top[ct] = top; default_absred[ct] = amap
            elif ct in default_top:
                jac = jaccard(top, default_top[ct])
                shared = [g for g in amap if g in default_absred[ct]]
                if len(shared) >= 10:
                    spr = spearmanr([amap[g] for g in shared],
                                    [default_absred[ct][g] for g in shared]).correlation
            rows.append(dict(setting=v["name"], context=ct, group=group_of(ct),
                             n_pcs=v["n_pcs"], k=v["k"], hvg=v["hvg"], source=v["source"],
                             universe=usize, fold_unw=round(fu, 3), fold_wt=round(fw, 3),
                             jaccard_top250=round(jac, 3) if jac == jac else np.nan,
                             spearman_absred=round(spr, 3) if spr == spr else np.nan))
            log(f"  {ct:16s} ({group_of(ct):8s}) uni={usize} foldunw={fu:.2f} foldwt={fw:.2f}"
                + ("" if is_default else f"  Jac={jac:.2f} Spr={spr:.2f}"))
        pd.DataFrame(rows).to_csv("step3_sensitivity_sweep.csv", index=False)  # checkpoint

    per = pd.DataFrame(rows)
    per.to_csv("step3_sensitivity_sweep.csv", index=False)
    log(f"\n[write] step3_sensitivity_sweep.csv ({len(per)} rows)")

    # per-setting summary: neuronal/glial mean fold + mean stability vs default
    srows = []
    for v in variants:
        sub = per[per.setting == v["name"]]
        neu = sub[sub.group == "Neuronal"]; gli = sub[sub.group == "Glial"]
        srows.append(dict(
            setting=v["name"], n_pcs=v["n_pcs"], k=v["k"], hvg=v["hvg"], source=v["source"],
            neuronal_fold=round(neu.fold_unw.mean(), 3) if len(neu) else np.nan,
            glial_fold=round(gli.fold_unw.mean(), 3) if len(gli) else np.nan,
            neu_jaccard_vs_default=round(neu.jaccard_top250.mean(), 3) if neu.jaccard_top250.notna().any() else np.nan,
            neu_spearman_vs_default=round(neu.spearman_absred.mean(), 3) if neu.spearman_absred.notna().any() else np.nan))
    summ = pd.DataFrame(srows)
    summ.to_csv("step3_sensitivity_summary.csv", index=False)
    log("[write] step3_sensitivity_summary.csv")
    log("\n================ SENSITIVITY SUMMARY ================")
    log(summ.to_string(index=False))
    log("\nRead-out: neuronal_fold should stay high and glial_fold low across all settings;")
    log("Jaccard/Spearman near the default show the ranking is robust to the parameter (answers R1.4).")
    log("HVGsource=union is the R1.1 check: if neuronal_fold holds, selecting HVGs on controls")
    log("does not lose case-aberrant signal.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true", help="1 setting x 3 contexts, then exit")
    args = ap.parse_args()
    try:
        run(selfcheck=args.selfcheck)
    finally:
        open("step3_sensitivity.log", "w", encoding="utf-8").write("\n".join(LOG))

if __name__ == "__main__":
    main()
