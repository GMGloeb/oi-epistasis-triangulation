"""Preprocess and analyze three independent human Osteogenesis Imperfecta (OI) GEO cohorts:
1. GSE163812: COL1A1 G425S patient vs. WT primary dermal fibroblasts (+/- XBP1s rescue)
2. GSE160207: Estonian OI (types I, III, IV COL1A1) vs. healthy whole blood RNA-seq
3. GSE157587: TERCELOI pediatric OI clinical trial MSCs (2nd Visit vs. Basal)
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
GEO_DIR = BASE_DIR / "data" / "geo_oi"


def process_gse163812() -> None:
    counts_df = pd.read_csv(GEO_DIR / "GSE163812_ESAT_counts.txt.gz", sep="\t")
    titles, sources = [], []
    with gzip.open(GEO_DIR / "GSE163812_series_matrix.txt.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1\t"):
                sources = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]

    meta = pd.DataFrame({"sample": sources, "title": titles})
    counts_df["Symbol_up"] = counts_df["Symbol"].astype(str).str.upper()
    sample_cols = [s for s in sources if s in counts_df.columns]
    counts = counts_df.groupby("Symbol_up")[sample_cols].sum()

    lib = counts.sum(axis=0)
    cpm = counts.div(lib, axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)

    wt_gfp = meta.loc[meta["title"].str.contains("WT\\+GFP"), "sample"].tolist()
    wt_xbp = meta.loc[meta["title"].str.contains("WT\\+XBP1"), "sample"].tolist()
    oi_gfp = meta.loc[meta["title"].str.contains("425S\\+GFP"), "sample"].tolist()
    oi_xbp = meta.loc[meta["title"].str.contains("425S\\+XBP1"), "sample"].tolist()

    keep = cpm.mean(axis=1) >= 1.0
    lfc_oi = log_cpm.loc[keep, oi_gfp].mean(axis=1) - log_cpm.loc[keep, wt_gfp].mean(axis=1)
    lfc_xbp_in_oi = log_cpm.loc[keep, oi_xbp].mean(axis=1) - log_cpm.loc[keep, oi_gfp].mean(axis=1)
    lfc_xbp_in_wt = log_cpm.loc[keep, wt_xbp].mean(axis=1) - log_cpm.loc[keep, wt_gfp].mean(axis=1)

    p_oi = stats.ttest_ind(log_cpm.loc[keep, oi_gfp].values, log_cpm.loc[keep, wt_gfp].values, axis=1, equal_var=False).pvalue
    p_xbp = stats.ttest_ind(log_cpm.loc[keep, oi_xbp].values, log_cpm.loc[keep, oi_gfp].values, axis=1, equal_var=False).pvalue

    de = pd.DataFrame({
        "gene": lfc_oi.index,
        "mean_cpm_wt": cpm.loc[keep, wt_gfp].mean(axis=1).values,
        "mean_cpm_oi": cpm.loc[keep, oi_gfp].mean(axis=1).values,
        "log2fc_oi_vs_wt": lfc_oi.values,
        "pval_oi_vs_wt": p_oi,
        "log2fc_xbp1_rescue_in_oi": lfc_xbp_in_oi.values,
        "pval_xbp1_rescue_in_oi": p_xbp,
        "log2fc_xbp1_in_wt": lfc_xbp_in_wt.values,
    })
    de.to_csv(GEO_DIR / "GSE163812_de_summary.csv", index=False)

    baseline_df = pd.DataFrame({
        "gene": counts.index,
        "wt_fibroblast_raw_mean": counts[wt_gfp].mean(axis=1).values,
        "oi_425s_fibroblast_raw_mean": counts[oi_gfp].mean(axis=1).values,
        "oi_425s_xbp1_raw_mean": counts[oi_xbp].mean(axis=1).values,
    })
    baseline_df.to_csv(GEO_DIR / "GSE163812_baseline_profiles.csv", index=False)
    print(f"[GSE163812] Saved {len(de)} expressed genes; sig (p<0.05) OI vs WT = {(de['pval_oi_vs_wt']<0.05).sum()}")


def process_gse160207() -> None:
    counts_df = pd.read_csv(GEO_DIR / "GSE160207_EE_OI_RNAseq_counts.txt.gz", sep="\t")
    counts_df["Symbol_up"] = counts_df["symbol"].astype(str).str.upper()
    oi_cols = [c for c in counts_df.columns if c.startswith("OI-")]
    ctrl_cols = [c for c in counts_df.columns if c.startswith("C-")]
    counts = counts_df.groupby("Symbol_up")[oi_cols + ctrl_cols].sum()

    lib = counts.sum(axis=0)
    cpm = counts.div(lib, axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    keep = cpm.mean(axis=1) >= 1.0

    lfc_oi = log_cpm.loc[keep, oi_cols].mean(axis=1) - log_cpm.loc[keep, ctrl_cols].mean(axis=1)
    p_oi = stats.ttest_ind(log_cpm.loc[keep, oi_cols].values, log_cpm.loc[keep, ctrl_cols].values, axis=1, equal_var=False).pvalue

    de = pd.DataFrame({
        "gene": lfc_oi.index,
        "mean_cpm_ctrl": cpm.loc[keep, ctrl_cols].mean(axis=1).values,
        "mean_cpm_oi": cpm.loc[keep, oi_cols].mean(axis=1).values,
        "log2fc_oi_blood_vs_ctrl": lfc_oi.values,
        "pval_oi_blood": p_oi,
    })
    de.to_csv(GEO_DIR / "GSE160207_de_summary.csv", index=False)
    baseline_df = pd.DataFrame({
        "gene": counts.index,
        "ctrl_blood_raw_mean": counts[ctrl_cols].mean(axis=1).values,
        "oi_blood_raw_mean": counts[oi_cols].mean(axis=1).values,
    })
    baseline_df.to_csv(GEO_DIR / "GSE160207_baseline_profiles.csv", index=False)
    print(f"[GSE160207] Saved {len(de)} expressed genes ({len(oi_cols)} OI vs {len(ctrl_cols)} Ctrl); sig (p<0.05) = {(de['pval_oi_blood']<0.05).sum()}")


def process_gse157587() -> None:
    df = pd.read_csv(GEO_DIR / "GSE157587_MatrixProcessed.tab.gz", sep="\t")
    df["gene"] = df["ID_REF"].astype(str).str.upper()
    basal_cols = [c for c in df.columns if "b rep" in c]
    v2_cols = [c for c in df.columns if "v2 rep" in c]
    mat = df.groupby("gene")[basal_cols + v2_cols].mean()

    # MatrixProcessed is log-scale array/normalized values; compute paired difference (2nd Visit - Basal)
    # Match patient pairs by prefix before 'b rep' / 'v2 rep'
    pairs = []
    for bc in basal_cols:
        prefix = bc.split("b rep")[0]
        vc = prefix + "v2 rep1"
        if vc in mat.columns:
            pairs.append((bc, vc))

    diffs = np.column_stack([mat[vc].values - mat[bc].values for bc, vc in pairs])
    mean_diff = diffs.mean(axis=1)
    p_paired = stats.ttest_1samp(diffs, 0.0, axis=1).pvalue
    de = pd.DataFrame({
        "gene": mat.index,
        "mean_basal": mat[basal_cols].mean(axis=1).values,
        "mean_v2": mat[v2_cols].mean(axis=1).values,
        "delta_terceloi_v2_vs_basal": mean_diff,
        "pval_terceloi_paired": p_paired,
    })
    de.to_csv(GEO_DIR / "GSE157587_de_summary.csv", index=False)
    print(f"[GSE157587] Saved {len(de)} genes across {len(pairs)} paired pediatric OI patients; sig (p<0.05) = {(de['pval_terceloi_paired']<0.05).sum()}")


if __name__ == "__main__":
    process_gse163812()
    process_gse160207()
    process_gse157587()
