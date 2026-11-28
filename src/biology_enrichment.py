#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
biology_enrichment.py  --  scRED revision, Reviewer 1 comment 7

R1.7: "Are there more SFARI genes identified by the method [than others]? What
are the functions of the top-ranked genes? Is there any difference between the
genes identified in different cell types? The biological insights require
further discussion."

Produces three things over the nine NEURONAL contexts, on the paper's default
universe (controls, 3000 HVGs) and legacy scoring (raw / holdout 0 / mask 0):

 1. SFARI recovery, scRED vs Wilcoxon  -> step4_sfari_counts.csv
      distinct SFARI genes in top-50/100/250 per context, and the union across
      neuronal contexts.
 2. Cross-cell-type structure           -> step4_crosscelltype.csv
      scRED top-50 genes, how many neuronal contexts each recurs in, and the
      context-specific vs shared split.
 3. GO Biological-Process enrichment of scRED top-100 per context
                                         -> step4_go_enrichment.csv
      via gseapy/Enrichr (needs internet). If unavailable, the top gene lists
      are saved to step4_scred_topgenes.csv so GO can be run separately.

RUN  (PowerShell, in F:\Norah\GeneGCN, venv active)
---------------------------------------------------
  pip install gseapy            # for the GO step (needs internet)
  python biology_enrichment.py --selfcheck     # 2 contexts, verify
  python biology_enrichment.py > step4_biology.log 2>&1
Paste step4_sfari_counts.csv and step4_go_enrichment.csv back.
"""

import argparse, os
import numpy as np
import pandas as pd
import scanpy as sc

import model_per_celltype as mpc
import cells_as_nodes as can
from model_per_celltype import (
    data_normalize, attach_celltype_from_meta, load_meta,
    select_highly_variable_genes, _apply_gene_filter_adata,
    CONTROL_PATH, PATIENT_PATH, META_PATH, CELLTYPE_COL, TOP_N_GENES,
    HVG_METHOD, MIN_CELLS,
)
from sfari_scoring import load_sfari

can.SCORE_MODE = "raw"; can.HOLDOUT_FRAC = 0.0; can.MASK_RATE = 0.0
mpc.DONOR_COL = "individual"

NEURONAL = ["L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST", "IN-SV2C", "IN-VIP", "Neu-mat"]
DEPTHS = [50, 100, 250]
GO_TOPN = 100
GO_LIBRARIES = ["GO_Biological_Process_2021"]

LOG = []
def log(*a):
    m = " ".join(str(x) for x in a); print(m); LOG.append(m)
def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)
def is_sfari(g, sfari):
    return (g in sfari) or (g.upper() in sfari)

def rank_scred(Xc, Xp, genes, seed=0):
    gn, absred, _, _ = can.cells_as_nodes_score(Xc, Xp, genes, seed=seed)
    return [str(gn[i]) for i in np.argsort(-np.asarray(absred))]

def rank_wilcoxon(Xc, Xp, genes):
    import anndata as ad
    X = np.vstack([Xc, Xp]).astype(np.float32)
    lab = np.array(["CTRL"] * Xc.shape[0] + ["PAT"] * Xp.shape[0])
    a = ad.AnnData(X); a.var_names = [str(g) for g in genes]; a.obs["grp"] = pd.Categorical(lab)
    sc.tl.rank_genes_groups(a, "grp", groups=["PAT"], reference="CTRL", method="wilcoxon")
    names = np.array(a.uns["rank_genes_groups"]["names"]["PAT"])
    scores = np.abs(np.array(a.uns["rank_genes_groups"]["scores"]["PAT"], float))
    return list(names[np.argsort(-scores)])

def context_universe(ctrl, pat):
    ctrl_f = _apply_gene_filter_adata(ctrl)
    pat_f = pat[:, list(ctrl_f.var_names)].copy()
    ctrl_hvg, pat_hvg, _ = select_highly_variable_genes(TOP_N_GENES, ctrl_f, pat_f, method=HVG_METHOD)
    genes = [str(g) for g in ctrl_hvg.var_names]
    return _dense(ctrl_hvg.X).astype(np.float32), _dense(pat_hvg.X).astype(np.float32), genes

def run(selfcheck=False):
    sfari, _ = load_sfari()
    log(f"SFARI genes loaded: {len(sfari)}")
    ctrl_full = data_normalize(sc.read_h5ad(CONTROL_PATH))
    pat_full = data_normalize(sc.read_h5ad(PATIENT_PATH))
    meta = load_meta(META_PATH)
    ctrl_full = attach_celltype_from_meta(ctrl_full, meta, "control")
    pat_full = attach_celltype_from_meta(pat_full, meta, "patient")

    contexts = NEURONAL[:2] if selfcheck else NEURONAL
    scred_top, count_rows = {}, []
    for ct in contexts:
        ctrl = ctrl_full[ctrl_full.obs[CELLTYPE_COL] == ct].copy()
        pat = pat_full[pat_full.obs[CELLTYPE_COL] == ct].copy()
        if ctrl.n_obs < MIN_CELLS or pat.n_obs < MIN_CELLS:
            log(f"  {ct} SKIP (too few cells)"); continue
        Xc, Xp, genes = context_universe(ctrl, pat)
        r_scred = rank_scred(Xc, Xp, genes, 0)
        r_wil = rank_wilcoxon(Xc, Xp, genes)
        scred_top[ct] = r_scred[:50]
        for d in DEPTHS:
            count_rows.append(dict(context=ct, depth=d,
                                   scred_sfari=sum(is_sfari(g, sfari) for g in r_scred[:d]),
                                   wilcoxon_sfari=sum(is_sfari(g, sfari) for g in r_wil[:d])))
        log(f"  {ct:10s} scRED top250 SFARI={count_rows[-1]['scred_sfari']}  "
            f"Wilcoxon={count_rows[-1]['wilcoxon_sfari']}")

    counts = pd.DataFrame(count_rows)
    # union of distinct SFARI genes across neuronal contexts (scRED top-250)
    union_scred = set()
    for ct, top in scred_top.items():
        union_scred |= {g for g in top if is_sfari(g, sfari)}
    counts.to_csv("step4_sfari_counts.csv", index=False)
    log(f"\n[write] step4_sfari_counts.csv")
    log(f"  distinct SFARI genes in scRED neuronal top-50 (union): {len(union_scred)}")

    # cross-cell-type recurrence from scRED top-50
    from collections import Counter
    rec = Counter()
    for top in scred_top.values():
        for g in set(top):
            rec[g] += 1
    cc = pd.DataFrame(sorted(rec.items(), key=lambda x: -x[1]), columns=["gene", "n_contexts"])
    cc["sfari"] = cc["gene"].apply(lambda g: is_sfari(g, sfari))
    cc.to_csv("step4_crosscelltype.csv", index=False)
    log(f"[write] step4_crosscelltype.csv "
        f"(recurrent genes in >=2 contexts: {int((cc.n_contexts >= 2).sum())}; "
        f"context-specific: {int((cc.n_contexts == 1).sum())})")

    # save top gene lists (also the fallback if GO can't run)
    topdf = pd.DataFrame({ct: (scred_top[ct] + [""] * 50)[:50] for ct in scred_top})
    topdf.to_csv("step4_scred_topgenes.csv", index=False)

    # GO enrichment via gseapy/Enrichr
    log("\n[GO] running Enrichr over scRED top-%d per context..." % GO_TOPN)
    go_rows = []
    try:
        import gseapy as gp
        for ct in scred_top:
            ctrl = ctrl_full[ctrl_full.obs[CELLTYPE_COL] == ct].copy()
            pat = pat_full[pat_full.obs[CELLTYPE_COL] == ct].copy()
            Xc, Xp, genes = context_universe(ctrl, pat)
            top = rank_scred(Xc, Xp, genes, 0)[:GO_TOPN]
            try:
                enr = gp.enrichr(gene_list=top, gene_sets=GO_LIBRARIES, organism="human", outdir=None)
                res = enr.results.sort_values("Adjusted P-value").head(5)
                for _, r in res.iterrows():
                    go_rows.append(dict(context=ct, term=r["Term"],
                                        adj_p=r["Adjusted P-value"], overlap=r["Overlap"],
                                        genes=r["Genes"]))
                log(f"  {ct:10s} top GO: {res.iloc[0]['Term']} (adj p={res.iloc[0]['Adjusted P-value']:.1e})")
            except Exception as e:
                log(f"  {ct:10s} GO failed: {e}")
        pd.DataFrame(go_rows).to_csv("step4_go_enrichment.csv", index=False)
        log("[write] step4_go_enrichment.csv")
    except ImportError:
        log("[GO] gseapy not installed. Run `pip install gseapy`, or send me "
            "step4_scred_topgenes.csv and I'll do GO separately.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    try:
        run(selfcheck=args.selfcheck)
    finally:
        open("step4_biology.log", "w", encoding="utf-8").write("\n".join(LOG))

if __name__ == "__main__":
    main()
