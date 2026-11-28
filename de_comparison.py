#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
de_comparison.py  --  scRED revision, Reviewer 2 comment 2 (and Reviewer 1 comment 5)

Reviewers' question
-------------------
"If Wilcoxon or pseudobulk DE also shows more enrichment in neurons than glia over
 the control-vs-control runs, then the neuronal pattern comes from the data and
 SFARI, not from scRED."

So we run CLASSICAL methods through the *same* pipeline scRED uses, by importing
your own modules -- model_per_celltype (data load, gene filter, HVG) and
sfari_scoring (universe_null, score_ranked). The DE folds are therefore directly
comparable to Table 2: same gene universe, same per-context null, same
SFARI_pct_fold, same donor-disjoint 8+8 negative control (5 seeds), same depth.

This file is deliberately structured to mirror check_negative_control_donor.py.
It replaces cells_as_nodes_score(A, test) with a differential-expression ranker,
and otherwise keeps the same donor split, the same group-A reference for BOTH the
negative control and the real contrast, and the same scoring call.

Methods
-------
  wilcoxon   : Scanpy rank_genes_groups(method='wilcoxon') on the HVG log1p-CPM cells; rank by |score|
  diffvar    : differential variability (vectorised Brown-Forsythe / Levene F) on the HVG cells
  pseudobulk : donor-level summed RAW counts -> DESeq2 (pydeseq2); rank by |Wald stat|
               (falls back to a donor-level Welch t-test if raw counts are unavailable)

Outputs (next to this script)
-----------------------------
  de_comparison_percontext.csv    method, context, group, depth, real(+-SD), neg(+-SD), gap, scRED ref
  step1_2_method_comparison_groupsummary.csv  method, group, depth, n, neg, real, favouring_real, Wilcoxon p
  de_comparison.log

RUN  (PowerShell, in F:\Norah\GeneGCN, venv active)
---------------------------------------------------
  pip install pydeseq2            # scanpy/scipy/anndata already present
  python de_comparison.py --selfcheck     # loads data + runs ONE split per method; VERIFY, then:
  python de_comparison.py > de_comparison.log 2>&1
Paste step1_2_method_comparison_groupsummary.csv back.
"""

import argparse, os, sys
import numpy as np
import pandas as pd
import scanpy as sc

# --- your pipeline (identical imports to check_negative_control_donor.py) -----
import model_per_celltype as mpc
import cells_as_nodes as can                     # scRED scorer (same module the neg-control script uses)
from model_per_celltype import (
    data_normalize, attach_celltype_from_meta, load_meta,
    select_highly_variable_genes, _apply_gene_filter_adata,
    CONTROL_PATH, PATIENT_PATH, META_PATH, CELLTYPE_COL,
    TOP_N_GENES, HVG_METHOD, MIN_CELLS,
)
from sfari_scoring import load_sfari, universe_null, score_ranked

# scRED legacy scoring mode -- the configuration the paper reports (matches the neg-control script)
can.SCORE_MODE = "raw"
can.HOLDOUT_FRAC = 0.0
can.MASK_RATE = 0.0

# --- config (matches the paper / the donor-level neg-control script) ----------
CONTEXTS = ["L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST", "IN-SV2C",
            "IN-VIP", "Neu-mat", "Neu-NRGN-I", "Neu-NRGN-II", "AST-FB",
            "AST-PP", "Microglia", "Oligodendrocytes", "OPC", "Endothelial"]
SEEDS = [0, 1, 2, 3, 4]
DEPTHS = [50, 100, 150, 200, 250]     # full sweep (also answers R1.6); primary = 250
PRIMARY_DEPTH = 250

DONOR_COL = "individual"
MIN_DONORS = 4
MIN_SIDE_CELLS = 20
MIN_DONORS_PER_SIDE = 2               # DESeq2 needs >= 2 donors per side

METHODS = ["mlp"]   # INCREMENTAL MLP run: merges into the shared method-comparison file.
#          full set is ["wilcoxon", "diffvar", "pseudobulk", "scred", "mlp"] -- rerunning a method
#          overwrites only its own rows; other methods already in the file are preserved (merge-on-write).

# output files (clean, step-labelled). Runs 1 and 2 are one comparison, so they share these.
OUT_PERCTX    = "step1_2_method_comparison_percontext.csv"
OUT_SUMMARY   = "step1_2_method_comparison_groupsummary.csv"
LEGACY_PERCTX = "de_comparison_percontext.csv"   # fallback: read Run-1's old output if the clean file isn't there yet

NEURONAL = {"L2/3", "L4", "L5/6", "L5/6-CC", "IN-PV", "IN-SST",
            "IN-SV2C", "IN-VIP", "Neu-mat"}
GLIAL = {"AST-FB", "AST-PP", "Microglia", "Oligodendrocytes", "OPC", "Endothelial"}
NRGN = {"Neu-NRGN-I", "Neu-NRGN-II"}
def group_of(ct):
    return "Neuronal" if ct in NEURONAL else "Glial" if ct in GLIAL else "NRGN" if ct in NRGN else "Other"

# scRED Table 2 (fold enrichment, k=250): context -> (real, neg)
SCRED_TABLE2 = {
    "L5/6-CC":(2.41,1.27), "IN-SV2C":(2.38,1.55), "IN-PV":(1.82,1.15), "L5/6":(2.11,1.49),
    "L4":(2.22,1.73), "IN-SST":(1.92,1.57), "IN-VIP":(1.65,1.33), "L2/3":(1.41,1.14),
    "OPC":(1.30,1.04), "Neu-mat":(1.90,1.70), "AST-FB":(1.10,1.05), "Neu-NRGN-I":(1.25,1.22),
    "AST-PP":(1.23,1.22), "Microglia":(1.19,1.19), "Neu-NRGN-II":(0.95,0.97),
    "Oligodendrocytes":(1.02,1.21), "Endothelial":(1.11,1.37),
}

mpc.DONOR_COL = DONOR_COL
def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)

# =============================================================================
# DE rankers  -- each returns a list of gene symbols, best-ranked first,
#                over the SAME HVG `genes` universe scRED ranks over.
# =============================================================================
def rank_wilcoxon(X_ref, X_test, genes):
    """Scanpy wilcoxon, |score|. X_ref/X_test: cells x genes, log1p CPM (HVG universe)."""
    import anndata as ad
    X = np.vstack([X_ref, X_test]).astype(np.float32)
    lab = np.array(["REF"] * X_ref.shape[0] + ["TEST"] * X_test.shape[0])
    a = ad.AnnData(X)
    a.var_names = [str(g) for g in genes]
    a.obs["grp"] = pd.Categorical(lab)
    sc.tl.rank_genes_groups(a, "grp", groups=["TEST"], reference="REF", method="wilcoxon")
    names = np.array(a.uns["rank_genes_groups"]["names"]["TEST"])
    scores = np.abs(np.array(a.uns["rank_genes_groups"]["scores"]["TEST"], float))
    return list(names[np.argsort(-scores)])

def rank_diffvar(X_ref, X_test, genes):
    """Vectorised median-centred Levene (Brown-Forsythe) F per gene; rank by F desc."""
    def absdev(M):
        return np.abs(M - np.median(M, axis=0))
    zA, zB = absdev(X_ref), absdev(X_test)
    nA, nB = zA.shape[0], zB.shape[0]
    mA, mB = zA.mean(0), zB.mean(0)
    grand = (zA.sum(0) + zB.sum(0)) / (nA + nB)
    ss_between = nA * (mA - grand) ** 2 + nB * (mB - grand) ** 2
    ss_within = ((zA - mA) ** 2).sum(0) + ((zB - mB) ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = (ss_between / 1) / (ss_within / (nA + nB - 2))
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    genes = np.asarray([str(g) for g in genes])
    return list(genes[np.argsort(-F)])

def rank_scred(X_train, X_test, genes, seed):
    """scRED cell-graph reconstruction-error deviation; rank by |RED| desc.
       Identical call to check_negative_control_donor.py: train on X_train, score X_test."""
    _, absred, _, _ = can.cells_as_nodes_score(X_train, X_test, genes, seed=seed)
    order = np.argsort(-np.asarray(absred))
    return [str(genes[i]) for i in order]

def rank_mlp(X_train, X_test, genes, seed, max_epochs=3000, patience=50, lr=1e-3, val_frac=0.1):
    """No-graph MLP autoencoder (same 3000-64-3000 shape as scRED), trained TO CONVERGENCE
       with early stopping on held-out control cells -- addresses R2.3b (undertrained MLP).
       RED readout identical to scRED: per-gene err(test) - err(train), rank by |RED|."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr = torch.tensor(np.asarray(X_train), dtype=torch.float32)
    Xte = torch.tensor(np.asarray(X_test), dtype=torch.float32)
    g = Xtr.shape[1]; h = 64
    n = Xtr.shape[0]; nval = max(1, int(n * val_frac))
    perm = torch.randperm(n); vidx, tidx = perm[:nval], perm[nval:]
    tr, va = Xtr[tidx], Xtr[vidx]
    net = nn.Sequential(nn.Linear(g, h), nn.ReLU(), nn.Linear(h, g))
    opt = torch.optim.Adam(net.parameters(), lr=lr); lossf = nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for ep in range(max_epochs):
        net.train(); opt.zero_grad()
        lossf(net(tr), tr).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(va), va).item()
        if vl < best - 1e-6:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        err_tr = ((net(Xtr) - Xtr) ** 2).mean(0).numpy()
        err_te = ((net(Xte) - Xte) ** 2).mean(0).numpy()
    red = err_te - err_tr
    return [str(genes[i]) for i in np.argsort(-np.abs(red))]

def _pseudobulk_matrix(counts, donors):
    """Sum raw counts per donor. counts: cells x genes; donors: per-cell labels.
       Returns (donor_names, matrix donors x genes)."""
    uniq = pd.unique(donors)
    rows = [np.asarray(counts[donors == d].sum(0)).ravel() for d in uniq]
    return list(map(str, uniq)), np.vstack(rows)

def rank_pseudobulk(ref_counts, ref_donors, test_counts, test_donors, genes, use_deseq):
    """Donor-level pseudobulk DE. REF side = group-A controls (reference),
       TEST side = group-B controls (neg) or patients (real)."""
    nref, Mref = _pseudobulk_matrix(ref_counts, ref_donors)
    ntest, Mtest = _pseudobulk_matrix(test_counts, test_donors)
    if len(nref) < MIN_DONORS_PER_SIDE or len(ntest) < MIN_DONORS_PER_SIDE:
        return None
    mat = np.vstack([Mref, Mtest])
    cond = np.array(["REF"] * len(nref) + ["TEST"] * len(ntest))
    names = nref + ntest
    gcols = [str(g) for g in genes]
    if use_deseq:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        cdf = pd.DataFrame(np.rint(mat).astype(int), index=names, columns=gcols)
        meta = pd.DataFrame({"condition": pd.Categorical(cond, categories=["REF", "TEST"])}, index=names)
        dds = DeseqDataSet(counts=cdf, metadata=meta, design="~condition", quiet=True)
        dds.deseq2()
        st = DeseqStats(dds, contrast=["condition", "TEST", "REF"], quiet=True)
        st.summary()
        stat = np.nan_to_num(np.abs(st.results_df["stat"].to_numpy(float)), nan=0.0)
        order = np.argsort(-stat)
        return [gcols[i] for i in order]
    else:
        # fallback: Welch t on log1p of donor sums (no counts model available)
        from scipy.stats import ttest_ind
        L = np.log1p(mat)
        a = L[cond == "REF"]; b = L[cond == "TEST"]
        t, _ = ttest_ind(b, a, axis=0, equal_var=False)
        t = np.nan_to_num(np.abs(t), nan=0.0)
        order = np.argsort(-t)
        return [gcols[i] for i in order]

# =============================================================================
def run_context(ct, ctrl_full, pat_full, ctrl_raw, pat_raw, sfari, sfari_w,
                use_deseq, rows, selfcheck_report=None):
    ctrl = ctrl_full[ctrl_full.obs[CELLTYPE_COL] == ct].copy()
    pat = pat_full[pat_full.obs[CELLTYPE_COL] == ct].copy()
    if ctrl.n_obs < MIN_CELLS or pat.n_obs < MIN_CELLS:
        print(f"\n=== {ct} ===\n  SKIP (too few cells)"); return
    if DONOR_COL not in ctrl.obs:
        print(f"\n=== {ct} ===\n  SKIP (donor column '{DONOR_COL}' not attached)"); return

    ctrl_f = _apply_gene_filter_adata(ctrl)
    pat_f = pat[:, list(ctrl_f.var_names)].copy()
    ctrl_hvg, pat_hvg, _ = select_highly_variable_genes(TOP_N_GENES, ctrl_f, pat_f, method=HVG_METHOD)

    genes = [str(g) for g in ctrl_hvg.var_names]
    Xc = _dense(ctrl_hvg.X).astype(np.float32)
    Xp = _dense(pat_hvg.X).astype(np.float32)
    donors_c = np.asarray(ctrl_hvg.obs[DONOR_COL].values)
    donors_p = np.asarray(pat_hvg.obs[DONOR_COL].values) if DONOR_COL in pat_hvg.obs else None
    uniq = np.unique(donors_c)

    null = universe_null(genes, sfari, sfari_w, DEPTHS, seed=0)
    base = null[PRIMARY_DEPTH]["pct_baseline"]
    grp = group_of(ct)
    print(f"\n=== {ct} ({grp}) ===")
    print(f"  control cells {Xc.shape[0]} ({len(uniq)} donors)   patient cells {Xp.shape[0]}   "
          f"|universe|={len(genes)}   SFARI baseline {base:.2f}%")
    if len(uniq) < MIN_DONORS:
        print(f"  SKIP (only {len(uniq)} control donors)"); return

    # raw counts for pseudobulk, same cells/genes universe
    pb_ok = "pseudobulk" in METHODS
    if pb_ok:
        rc = ctrl_raw[(ctrl_raw.obs[CELLTYPE_COL] == ct)]
        rp = pat_raw[(pat_raw.obs[CELLTYPE_COL] == ct)]
        gset = [g for g in genes if g in set(map(str, rc.var_names))]
        if len(gset) < 0.9 * len(genes):
            print(f"  [pseudobulk] WARN only {len(gset)}/{len(genes)} HVGs found in raw matrix")
        rc = rc[:, gset]; rp = rp[:, gset]
        Rc = _dense(rc.X); Rp = _dense(rp.X)
        rdon_c = np.asarray(rc.obs[DONOR_COL].values)
        rdon_p = np.asarray(rp.obs[DONOR_COL].values)
        genes_pb = [str(g) for g in gset]

    # donor-disjoint splits (identical scheme to the neg-control script)
    splits = []
    for seed in SEEDS:
        rs = np.random.RandomState(1000 + seed)
        sh = rs.permutation(uniq); half = len(sh) // 2
        splits.append((set(sh[:half]), set(sh[half:])))

    for method in METHODS:
        neg_f = {d: [] for d in DEPTHS}
        real_f = {d: [] for d in DEPTHS}
        for seed, (gA, gB) in zip(SEEDS, splits):
            inA = np.array([d in gA for d in donors_c])
            inB = ~inA
            if inA.sum() < MIN_SIDE_CELLS or inB.sum() < MIN_SIDE_CELLS:
                continue
            try:
                if method == "pseudobulk":
                    rinA = np.array([d in gA for d in rdon_c]); rinB = ~rinA
                    ranked_n = rank_pseudobulk(Rc[rinA], rdon_c[rinA], Rc[rinB], rdon_c[rinB], genes_pb, use_deseq)
                    ranked_r = rank_pseudobulk(Rc[rinA], rdon_c[rinA], Rp, rdon_p, genes_pb, use_deseq)
                elif method == "scred":
                    ranked_n = rank_scred(Xc[inA], Xc[inB], genes, seed)   # NEG: train A, score B (both control)
                    ranked_r = rank_scred(Xc[inA], Xp, genes, seed)        # REAL: train A, score patients
                elif method == "mlp":
                    ranked_n = rank_mlp(Xc[inA], Xc[inB], genes, seed)     # NEG: train A, score B (both control)
                    ranked_r = rank_mlp(Xc[inA], Xp, genes, seed)          # REAL: train A, score patients
                else:
                    ranker = rank_wilcoxon if method == "wilcoxon" else rank_diffvar
                    ranked_n = ranker(Xc[inA], Xc[inB], genes)   # NEG: A vs B (both control)
                    ranked_r = ranker(Xc[inA], Xp, genes)        # REAL: A vs patients
            except Exception as e:
                print(f"  [{method} seed={seed}] failed: {e}"); continue
            if ranked_n is None or ranked_r is None:
                continue
            s_n = score_ranked(ranked_n, sfari, sfari_w, null, DEPTHS)
            s_r = score_ranked(ranked_r, sfari, sfari_w, null, DEPTHS)
            for d in DEPTHS:
                neg_f[d].append(s_n[d]["SFARI_pct_fold"])
                real_f[d].append(s_r[d]["SFARI_pct_fold"])
            if selfcheck_report is not None:
                selfcheck_report.append((ct, method, s_r[PRIMARY_DEPTH]["SFARI_pct_fold"],
                                         s_n[PRIMARY_DEPTH]["SFARI_pct_fold"], ranked_r[:5]))
                break  # one split only in selfcheck

        for d in DEPTHS:
            rf, nf = np.array(real_f[d], float), np.array(neg_f[d], float)
            if len(rf) == 0 and len(nf) == 0:
                continue
            rows.append(dict(
                method=method, context=ct, group=grp, depth=d,
                real_mean=round(np.nanmean(rf), 3) if len(rf) else np.nan,
                real_sd=round(np.nanstd(rf, ddof=1), 3) if len(rf) > 1 else 0.0,
                neg_mean=round(np.nanmean(nf), 3) if len(nf) else np.nan,
                neg_sd=round(np.nanstd(nf, ddof=1), 3) if len(nf) > 1 else 0.0,
                gap=round(np.nanmean(rf) - np.nanmean(nf), 3) if (len(rf) and len(nf)) else np.nan,
                n_seeds=min(len(rf), len(nf)),
                scred_real=SCRED_TABLE2.get(ct, (np.nan, np.nan))[0],
                scred_neg=SCRED_TABLE2.get(ct, (np.nan, np.nan))[1]))
        if real_f[PRIMARY_DEPTH]:
            print(f"  [{method:10s}] k{PRIMARY_DEPTH}  "
                  f"REAL {np.nanmean(real_f[PRIMARY_DEPTH]):.2f}  NEG {np.nanmean(neg_f[PRIMARY_DEPTH]):.2f}")

# =============================================================================
def _detect_integer_counts(adata, n=2000):
    X = adata.X[:n] if adata.n_obs > n else adata.X
    X = _dense(X)
    if X.size == 0:
        return False
    frac_nonint = np.mean(np.abs(X - np.rint(X)) > 1e-6)
    return (X.min() >= 0) and (frac_nonint < 0.02)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true",
                    help="load data, run ONE split per method on the first valid contexts, then exit")
    args = ap.parse_args()

    sfari, sfari_w = load_sfari()
    print(f"SFARI genes loaded: {len(sfari)}")

    ctrl_full = data_normalize(sc.read_h5ad(CONTROL_PATH))
    pat_full = data_normalize(sc.read_h5ad(PATIENT_PATH))
    meta = load_meta(META_PATH)
    ctrl_full = attach_celltype_from_meta(ctrl_full, meta, "control")
    pat_full = attach_celltype_from_meta(pat_full, meta, "patient")
    if DONOR_COL not in ctrl_full.obs:
        raise SystemExit(f"Donor column '{DONOR_COL}' not attached to control cells.")

    # raw (un-normalised) copies for pseudobulk counts
    use_deseq = True
    ctrl_raw = pat_raw = None
    if "pseudobulk" in METHODS:
        ctrl_raw = attach_celltype_from_meta(sc.read_h5ad(CONTROL_PATH), meta, "control")
        pat_raw = attach_celltype_from_meta(sc.read_h5ad(PATIENT_PATH), meta, "patient")
        if not _detect_integer_counts(ctrl_raw):
            use_deseq = False
            print("[pseudobulk] raw matrix is NOT integer counts -> using donor-level Welch t "
                  "fallback (label 'pseudobulk' = pseudobulk-t). If you have a counts layer/file, "
                  "point ctrl_raw/pat_raw at it for true DESeq2.")
        else:
            try:
                import pydeseq2  # noqa
                print("[pseudobulk] raw integer counts detected -> DESeq2 (pydeseq2)")
            except Exception:
                use_deseq = False
                print("[pseudobulk] pydeseq2 not installed -> donor-level Welch t fallback. "
                      "pip install pydeseq2 for true DESeq2.")

    print(f"[config] donor-level split on '{DONOR_COL}'  methods={METHODS}  "
          f"control donors total: {ctrl_full.obs[DONOR_COL].nunique()}")

    rows = []
    if args.selfcheck:
        print("\n=== SELF-CHECK: one split per method on first 3 valid contexts ===")
        rep = []
        done = 0
        for ct in CONTEXTS:
            before = len(rep)
            run_context(ct, ctrl_full, pat_full, ctrl_raw, pat_raw, sfari, sfari_w,
                        use_deseq, rows, selfcheck_report=rep)
            if len(rep) > before:
                done += 1
            if done >= 3:
                break
        print("\n  context     method      REAL   NEG    top5 real-contrast genes")
        for ct, m, r, n, top in rep:
            print(f"  {ct:10s} {m:10s} {r:5.2f} {n:5.2f}  {top}")
        print("\nIf REAL/NEG look sane and baselines matched Table 1, run without --selfcheck.")
        return

    # merge-on-write: preserve rows for methods NOT in this run (read BEFORE any checkpoint overwrite)
    carry = []
    prior_path = OUT_PERCTX if os.path.exists(OUT_PERCTX) else (LEGACY_PERCTX if os.path.exists(LEGACY_PERCTX) else None)
    if prior_path:
        prior = pd.read_csv(prior_path)
        carry = prior[~prior["method"].isin(METHODS)].to_dict("records")
        if carry:
            print(f"[merge] preserving {len(carry)} rows from methods "
                  f"{sorted(set(r['method'] for r in carry))} already in {prior_path}")

    for ct in CONTEXTS:
        run_context(ct, ctrl_full, pat_full, ctrl_raw, pat_raw, sfari, sfari_w, use_deseq, rows)
        pd.DataFrame(carry + rows).to_csv(OUT_PERCTX, index=False)  # checkpoint each context

    per = pd.DataFrame(carry + rows)
    per.to_csv(OUT_PERCTX, index=False)
    print(f"\n[write] {OUT_PERCTX} ({len(per)} rows; {len(rows)} new, {len(carry)} carried over)")

    from scipy.stats import wilcoxon
    srows = []
    for method in per["method"].unique():
        for grp in ["Neuronal", "Glial", "NRGN"]:
            for d in DEPTHS:
                sub = per[(per.method == method) & (per.group == grp) & (per.depth == d)].dropna(subset=["real_mean", "neg_mean"])
                if len(sub) == 0:
                    continue
                real = sub["real_mean"].to_numpy(); neg = sub["neg_mean"].to_numpy()
                fav = int((real > neg).sum())
                p = np.nan
                if len(sub) >= 3 and np.any(real != neg):
                    try: p = wilcoxon(real, neg).pvalue
                    except Exception: p = np.nan
                srows.append(dict(method=method, group=grp, depth=d, n=len(sub),
                                  neg=round(neg.mean(), 3), real=round(real.mean(), 3),
                                  favouring_real=f"{fav} of {len(sub)}",
                                  wilcoxon_p=round(p, 4) if p == p else np.nan))
    summ = pd.DataFrame(srows)
    summ.to_csv(OUT_SUMMARY, index=False)
    print(f"[write] {OUT_SUMMARY}")
    print("\n================ GROUP SUMMARY (k=250) ================")
    print(summ[summ.depth == PRIMARY_DEPTH].to_string(index=False))
    print("\nscRED reference: neuronal REAL 1.98 / NEG 1.44 (gap 0.54, p=0.0039); glial 1.16/1.18 (p=1.0).")
    print("R2.2 is answered if each DE method's neuronal REAL is below scRED's and/or it does")
    print("not reproduce the neuron>>glia separation.")

if __name__ == "__main__":
    main()
