"""Study 3: Disease-State-Conditioned Epistasis & Multi-Omic Triangulation in OI.

Stages executed via local `google/cellgemma-e4b` (bfloat16 MPS):
  1. replicates : 8 priority drugs x 8 biological replicates (4 WT + 4 COL1A1 G425S, tahoe)
                  + 4 priority CRISPR KDs x 8 replicates (WT vs 425S, rpe1) = 96 runs.
  2. blood      : 2 OI immune/fibrotic cytokines (TGFB1, IL6) x 12 whole-blood donors
                  from GSE160207 (5 healthy C-1..C-5 vs 7 OI patients OI-1..OI-7, parse) = 24 runs.
  3. epistasis  : Pairwise double-knockdown epistasis screen on OI 425S mean baseline (rpe1):
                  13 single KDs (COL1A1 + 12 modifiers) + 12 COL1A1+Modifier doubles = 25 runs.
  4. analyze    : Paired replicate Welch/paired stats on dd_residual, 4-regime epistatic
                  gene/drug classification, empirical GSE163812 WT-vs-425S XBP1s validation,
                  and pairwise genetic buffering vs. synthetic exacerbation quantification.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cache_utils import load_cache_npz
from cellgemma_oi_core import (
    CellGemmaLocalRunner,
    format_combo_perturbation,
    format_crispr_perturbation,
    format_cytokine_perturbation,
    format_drug_perturbation,
)

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
GEO_DIR = DATA_DIR / "geo_oi"
RES_DIR = BASE / "results"
S3_CACHE = RES_DIR / "study3_lfc_cache"
S3_CKPT = RES_DIR / "study3_predictions.jsonl"

TARGET_SUMS = {
    "tahoe": 2200.0,
    "rpe1": 12800.0,
    "parse": 50000.0,
}

PRIORITY_DRUGS = [
    "Panobinostat",
    "ISRIB",
    "Carbamazepine",
    "Bortezomib",
    "Bardoxolone methyl",
    "Raloxifene",
    "4-Phenylbutyrate",
    "Ceapin-A7",
]

REPLICATE_CRISPRS = ["XBP1", "COL1A1", "TGFBR1", "DDIT3"]
BLOOD_CYTOKINES = ["TGFB1", "IL6"]
EPISTASIS_MODIFIERS = [
    "TGFBR1",
    "SMAD3",
    "SERPINE1",
    "DDIT3",
    "EIF2AK3",
    "ERN1",
    "XBP1",
    "SFRP1",
    "HDAC1",
    "GPX4",
    "IL6",
    "TNFSF11",
]

STEER_MODULES = {
    "Folding_ECM_Up": [
        "P4HB", "P3H1", "CRTAP", "FKBP10", "PLOD2", "SERPINH1",
        "HSPA5", "HSP90B1", "DNAJB9", "CALR", "CANX", "HYOU1",
        "PDIA4", "SQSTM1", "P4HA1", "COL1A1", "COL1A2", "COL6A1", "COL6A2",
    ],
    "Osteo_Redox_Up": [
        "RUNX2", "SP7", "ALPL", "BGLAP", "SPP1", "CTNNB1", "LRP5",
        "TNFRSF11B", "GPX4", "SLC7A11", "NFE2L2", "NFE2L1", "TXNRD1", "SUCO", "EIF1",
    ],
    "TGFb_Fibrosis_Axis": [
        "TGFBR1", "TGFBR2", "SMAD3", "SMAD2", "SERPINE1", "CCN2",
        "POSTN", "ACTA2", "SPARC", "TIMP1", "IGFBP5", "COL11A1",
    ],
    "Apoptotic_Inflamm_Axis": [
        "DDIT3", "ATF4", "PPP1R15A", "TRIB3", "IL6", "CCL2",
        "IL33", "TNF", "IL1B", "SFRP1", "TNFSF11",
    ],
    "Mito_Housekeeping_Axis": [
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-ATP6", "MT-ND1", "MT-ND4",
        "EEF2", "EEF1A1", "RPLP1", "RPS3",
    ],
}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    pvals = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(pvals, np.nan)
    valid = np.isfinite(pvals)
    pv = pvals[valid]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty_like(pv)
    res[order] = adj
    out[valid] = res
    return out


def compute_steer(vec: np.ndarray, g2i: dict[str, int]) -> dict[str, float]:
    out = {}
    for mname, mgenes in STEER_MODULES.items():
        idxs = [g2i[g] for g in mgenes if g in g2i]
        vals = vec[idxs] if idxs else np.array([0.0])
        out[mname] = float(vals.mean())
    mito_drop = max(0.0, -out["Mito_Housekeeping_Axis"])
    out["raw_steer_score"] = (
        1.5 * out["Folding_ECM_Up"]
        + 1.0 * out["Osteo_Redox_Up"]
        - 1.5 * out["TGFb_Fibrosis_Axis"]
        - 1.0 * out["Apoptotic_Inflamm_Axis"]
        - 0.5 * mito_drop
    )
    return out


def load_done() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if S3_CKPT.exists():
        with open(S3_CKPT, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["run_id"]] = rec
    return done


def load_gse163812_replicates() -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Return sample raw count dicts and group labels for 4 WT+GFP and 4 425S+GFP replicates."""
    counts_df = pd.read_csv(GEO_DIR / "GSE163812_ESAT_counts.txt.gz", sep="\t")
    titles, sources = [], []
    with gzip.open(GEO_DIR / "GSE163812_series_matrix.txt.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1\t"):
                sources = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]

    counts_df["Symbol_up"] = counts_df["Symbol"].astype(str).str.upper()
    sample_cols = [s for s in sources if s in counts_df.columns]
    grouped = counts_df.groupby("Symbol_up")[sample_cols].sum()

    profiles: dict[str, dict[str, float]] = {}
    groups: dict[str, str] = {}
    for src, ttl in zip(sources, titles):
        if "WT+GFP" in ttl:
            rep = ttl.split("rep")[-1]
            key = f"WT_rep{rep}"
            profiles[key] = grouped[src].to_dict()
            groups[key] = "WT"
        elif "425S+GFP" in ttl:
            rep = ttl.split("rep")[-1]
            key = f"425S_rep{rep}"
            profiles[key] = grouped[src].to_dict()
            groups[key] = "OI_425S"
    return profiles, groups


def load_gse160207_replicates() -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Return individual whole-blood sample raw count maps (C-1..C-5 vs OI-1..OI-7)."""
    counts_df = pd.read_csv(GEO_DIR / "GSE160207_EE_OI_RNAseq_counts.txt.gz", sep="\t")
    counts_df["Symbol_up"] = counts_df["symbol"].astype(str).str.upper()
    cols = sorted([c for c in counts_df.columns if c.startswith(("C-", "OI-"))])
    grouped = counts_df.groupby("Symbol_up")[cols].sum()
    profiles = {c: grouped[c].to_dict() for c in cols}
    groups = {c: ("Blood_Ctrl" if c.startswith("C-") else "Blood_OI") for c in cols}
    return profiles, groups


def load_425s_mean_map() -> dict[str, float]:
    df = pd.read_csv(GEO_DIR / "GSE163812_baseline_profiles.csv")
    return dict(zip(df["gene"], df["oi_425s_fibroblast_raw_mean"]))


def run_one(
    runner: CellGemmaLocalRunner,
    done: dict[str, dict[str, Any]],
    run_id: str,
    stage: str,
    kind: str,
    pert_name: str,
    context_id: str,
    condition_group: str,
    dataset: str,
    expr_map: dict[str, float],
    pert_text: str,
    extra: dict[str, Any] | None = None,
) -> None:
    if run_id in done and (S3_CACHE / f"{run_id}.npz").exists():
        print(f"  [SKIP] {run_id}")
        return

    genes, ctrl, base = runner.build_custom_control(dataset, expr_map, target_sum=TARGET_SUMS[dataset])
    res = runner.predict(
        dataset=dataset,
        perturbation_text=pert_text,
        genes=genes,
        ctrl_expr=ctrl,
        baseline=base,
        temperature=0.0,
        max_new_tokens=256,
        seed=42,
    )
    np.savez_compressed(
        S3_CACHE / f"{run_id}.npz",
        pred_lfc=res["pred_lfc"].astype(np.float32),
        residual_vec=res["residual_vec"].astype(np.float32),
        genes=np.array(genes),
    )
    rec: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "kind": kind,
        "pert_name": pert_name,
        "context_id": context_id,
        "condition_group": condition_group,
        "dataset": dataset,
        "gen_meta": res["gen_meta"],
        "n_up": len(res["up_genes"]),
        "n_down": len(res["down_genes"]),
        "up_genes": res["up_genes"],
        "down_genes": res["down_genes"],
    }
    if extra:
        rec.update(extra)
    with open(S3_CKPT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    done[run_id] = rec
    gm = res["gen_meta"]
    print(
        f"  [DONE] {run_id:42s} | {gm['elapsed_s']:5.1f}s ({gm['tok_per_s']:.1f} tok/s) | "
        f"+{len(res['up_genes']):2d}/-{len(res['down_genes']):2d} | top+={res['up_genes'][:4]} top-={res['down_genes'][:4]}"
    )


def run_replicates(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 3 STEP 3.1/3.2: Paired Biological Replicates (4 WT vs 4 OI 425S) ===")
    rep_maps, rep_groups = load_gse163812_replicates()
    rep_order = ["WT_rep1", "WT_rep2", "WT_rep3", "WT_rep4", "425S_rep1", "425S_rep2", "425S_rep3", "425S_rep4"]

    drugs = pd.read_csv(DATA_DIR / "oi_drug_library.csv").set_index("drug_name")
    for dname in PRIORITY_DRUGS:
        dm = drugs.loc[dname]
        pert = format_drug_perturbation(dname, str(dm["canonical_smiles"]), float(dm["concentration_um"]))
        for rep_id in rep_order:
            run_one(
                runner, done,
                run_id=f"S3_repDrug_{dname.replace(' ', '_').replace('-', '')}_{rep_id}",
                stage="S3_Rep_Drug",
                kind="drug_replicate",
                pert_name=dname,
                context_id=rep_id,
                condition_group=rep_groups[rep_id],
                dataset="tahoe",
                expr_map=rep_maps[rep_id],
                pert_text=pert,
                extra={"cross_field_class": str(dm["cross_field_class"]), "concentration_um": float(dm["concentration_um"])},
            )

    for g in REPLICATE_CRISPRS:
        pert = format_crispr_perturbation(g, runner.kg)
        for rep_id in rep_order:
            run_one(
                runner, done,
                run_id=f"S3_repCRISPR_{g}_{rep_id}",
                stage="S3_Rep_CRISPR",
                kind="crispr_replicate",
                pert_name=g,
                context_id=rep_id,
                condition_group=rep_groups[rep_id],
                dataset="rpe1",
                expr_map=rep_maps[rep_id],
                pert_text=pert,
            )


def run_blood(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 3 BLOOD COHORT: GSE160207 Whole Blood (5 Ctrl vs 7 OI) ===")
    blood_maps, blood_groups = load_gse160207_replicates()
    sample_order = sorted([k for k in blood_maps if k.startswith("C-")]) + sorted([k for k in blood_maps if k.startswith("OI-")])
    for cy in BLOOD_CYTOKINES:
        pert = format_cytokine_perturbation(cy, runner.kg)
        for sid in sample_order:
            run_one(
                runner, done,
                run_id=f"S3_bloodCyto_{cy}_{sid.replace('-', '')}",
                stage="S3_Blood_Cytokine",
                kind="blood_cytokine",
                pert_name=cy,
                context_id=sid,
                condition_group=blood_groups[sid],
                dataset="parse",
                expr_map=blood_maps[sid],
                pert_text=pert,
            )


def run_epistasis(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 3 STEP 3.3: Pairwise Double-KD Epistasis Screen (COL1A1 + Modifier on 425S) ===")
    oi_map = load_425s_mean_map()
    single_genes = ["COL1A1"] + EPISTASIS_MODIFIERS
    for g in single_genes:
        pert = format_crispr_perturbation(g, runner.kg)
        run_one(
            runner, done,
            run_id=f"S3_epiSingle_{g}",
            stage="S3_Epi_Single",
            kind="single_kd_425s",
            pert_name=g,
            context_id="425S_mean",
            condition_group="OI_425S",
            dataset="rpe1",
            expr_map=oi_map,
            pert_text=pert,
        )

    col_block = format_crispr_perturbation("COL1A1", runner.kg)
    for mod in EPISTASIS_MODIFIERS:
        mod_block = format_crispr_perturbation(mod, runner.kg)
        pert = format_combo_perturbation([col_block, mod_block])
        run_one(
            runner, done,
            run_id=f"S3_epiDouble_COL1A1_{mod}",
            stage="S3_Epi_Double",
            kind="double_kd_425s",
            pert_name=f"COL1A1+{mod}",
            context_id="425S_mean",
            condition_group="OI_425S",
            dataset="rpe1",
            expr_map=oi_map,
            pert_text=pert,
            extra={"modifier_gene": mod},
        )


def analyze() -> None:
    """Compute replicate-level ddLFC, epistatic classes, empirical XBP1s check, and double-KD epistasis."""
    if not S3_CKPT.exists():
        raise FileNotFoundError(f"Missing {S3_CKPT}")
    recs = []
    seen = set()
    with open(S3_CKPT, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["run_id"] not in seen:
                    seen.add(r["run_id"])
                    recs.append(r)

    # 1. Score every inference individually
    all_rows = []
    vecs: dict[str, tuple[list[str], np.ndarray]] = {}
    for r in recs:
        arr = load_cache_npz(S3_CACHE / f"{r['run_id']}.npz")
        genes = arr["genes"].tolist()
        res_vec = arr["residual_vec"].astype(np.float64)
        vecs[r["run_id"]] = (genes, res_vec)
        g2i = {g: i for i, g in enumerate(genes)}
        m = compute_steer(res_vec, g2i)
        all_rows.append({
            "run_id": r["run_id"],
            "stage": r["stage"],
            "kind": r["kind"],
            "pert_name": r["pert_name"],
            "context_id": r["context_id"],
            "condition_group": r["condition_group"],
            "dataset": r["dataset"],
            "n_up": r["n_up"],
            "n_down": r["n_down"],
            **{k: round(v, 5) for k, v in m.items()},
        })
    all_df = pd.DataFrame(all_rows)
    all_df.to_csv(RES_DIR / "study3_all_runs.csv", index=False)

    # 2. Compute Drug & CRISPR paired replicate ddLFC summary (OI_425S vs WT; Blood_OI vs Blood_Ctrl)
    rep_stats = []
    gene_epistasis_rows = []
    for stage in ("S3_Rep_Drug", "S3_Rep_CRISPR", "S3_Blood_Cytokine"):
        sub_df = all_df[all_df["stage"] == stage]
        if len(sub_df) == 0:
            continue
        for pname in sub_df["pert_name"].unique():
            psub = sub_df[sub_df["pert_name"] == pname]
            if stage == "S3_Blood_Cytokine":
                oi_ids = psub.loc[psub["condition_group"] == "Blood_OI", "run_id"].tolist()
                wt_ids = psub.loc[psub["condition_group"] == "Blood_Ctrl", "run_id"].tolist()
            else:
                # Replicate-matched pairs (rep1..rep4)
                oi_ids = [psub.loc[psub["context_id"] == f"425S_rep{i}", "run_id"].values[0] for i in range(1, 5)]
                wt_ids = [psub.loc[psub["context_id"] == f"WT_rep{i}", "run_id"].values[0] for i in range(1, 5)]

            genes = vecs[oi_ids[0]][0]
            mat_oi = np.vstack([vecs[rid][1] for rid in oi_ids])  # (n_oi, G)
            mat_wt = np.vstack([vecs[rid][1] for rid in wt_ids])  # (n_wt, G)

            steer_oi = psub.loc[psub["run_id"].isin(oi_ids), "raw_steer_score"].values
            steer_wt = psub.loc[psub["run_id"].isin(wt_ids), "raw_steer_score"].values
            t_steer, p_steer = stats.ttest_ind(steer_oi, steer_wt, equal_var=False)

            fold_oi = psub.loc[psub["run_id"].isin(oi_ids), "Folding_ECM_Up"].values
            fold_wt = psub.loc[psub["run_id"].isin(wt_ids), "Folding_ECM_Up"].values
            tgfb_oi = psub.loc[psub["run_id"].isin(oi_ids), "TGFb_Fibrosis_Axis"].values
            tgfb_wt = psub.loc[psub["run_id"].isin(wt_ids), "TGFb_Fibrosis_Axis"].values
            apop_oi = psub.loc[psub["run_id"].isin(oi_ids), "Apoptotic_Inflamm_Axis"].values
            apop_wt = psub.loc[psub["run_id"].isin(wt_ids), "Apoptotic_Inflamm_Axis"].values

            dd_mean = mat_oi.mean(axis=0) - mat_wt.mean(axis=0)
            mu_oi = mat_oi.mean(axis=0)
            mu_wt = mat_wt.mean(axis=0)
            active = (np.abs(mu_oi) > 1e-5) | (np.abs(mu_wt) > 1e-5)
            p_genes = np.full(len(genes), np.nan)
            if active.sum() > 0:
                p_genes[active] = stats.ttest_ind(mat_oi[:, active], mat_wt[:, active], axis=0, equal_var=False).pvalue
            fdr_genes = bh_fdr(p_genes)

            # Epistatic classification across active genes and at agent level
            dd_steer = float(steer_oi.mean() - steer_wt.mean())
            dd_apop = float(apop_oi.mean() - apop_wt.mean())
            if float(steer_oi.mean()) > 0.05 and dd_steer > 0.015:
                regime = "OI-Selective Rescue"
            elif float(steer_oi.mean()) < 0.0 and dd_apop > 0.01:
                regime = "OI Sensitization / Vulnerability"
            elif float(steer_wt.mean()) > 0.04 and dd_steer < -0.02:
                regime = "OI Resistance / Buffering"
            elif abs(dd_steer) <= 0.02 and (float(steer_oi.mean()) > 0.05 or abs(float(tgfb_oi.mean())) > 0.04):
                regime = "Invariant Core Response"
            else:
                regime = "Moderate / Mixed Epistasis"

            n_sig_dd = int(np.sum(np.nan_to_num(fdr_genes, nan=1.0) < 0.10))
            n_nom_dd = int(np.sum(np.nan_to_num(p_genes, nan=1.0) < 0.05))
            top_pos_idx = np.argsort(dd_mean)[::-1][:6]
            top_neg_idx = np.argsort(dd_mean)[:6]

            rep_stats.append({
                "stage": stage,
                "pert_name": pname,
                "n_oi": len(oi_ids),
                "n_wt": len(wt_ids),
                "mean_steer_oi": round(float(steer_oi.mean()), 5),
                "sd_steer_oi": round(float(steer_oi.std(ddof=1)), 5),
                "mean_steer_wt": round(float(steer_wt.mean()), 5),
                "sd_steer_wt": round(float(steer_wt.std(ddof=1)), 5),
                "dd_steer": round(dd_steer, 5),
                "welch_t_steer": round(float(t_steer), 4) if np.isfinite(t_steer) else np.nan,
                "welch_p_steer": float(p_steer) if np.isfinite(p_steer) else np.nan,
                "dd_folding_ecm": round(float(fold_oi.mean() - fold_wt.mean()), 5),
                "dd_tgfb_fibrosis": round(float(tgfb_oi.mean() - tgfb_wt.mean()), 5),
                "dd_apop_inflamm": round(dd_apop, 5),
                "n_nom_p05_genes": n_nom_dd,
                "n_fdr10_genes": n_sig_dd,
                "cosine_oi_vs_wt": round(
                    float(np.dot(mu_oi, mu_wt) / (np.linalg.norm(mu_oi) * np.linalg.norm(mu_wt) + 1e-12)), 4
                ),
                "epistatic_regime": regime,
                "top_oi_enriched_dd": "; ".join(f"{genes[i]}({dd_mean[i]:+.3f})" for i in top_pos_idx if dd_mean[i] > 0.05),
                "top_oi_depleted_dd": "; ".join(f"{genes[i]}({dd_mean[i]:+.3f})" for i in top_neg_idx if dd_mean[i] < -0.05),
            })

            for i in np.where(active)[0]:
                if abs(dd_mean[i]) > 0.15 or (np.isfinite(p_genes[i]) and p_genes[i] < 0.05):
                    gene_epistasis_rows.append({
                        "stage": stage,
                        "pert_name": pname,
                        "gene": genes[i],
                        "mean_oi": round(float(mu_oi[i]), 5),
                        "mean_wt": round(float(mu_wt[i]), 5),
                        "dd_residual": round(float(dd_mean[i]), 5),
                        "pval": float(p_genes[i]) if np.isfinite(p_genes[i]) else np.nan,
                        "fdr": float(fdr_genes[i]) if np.isfinite(fdr_genes[i]) else np.nan,
                    })

    rep_df = pd.DataFrame(rep_stats)
    rep_df.to_csv(RES_DIR / "study3_replicate_epistasis_summary.csv", index=False)
    pd.DataFrame(gene_epistasis_rows).to_csv(RES_DIR / "study3_gene_level_dd_shifts.csv", index=False)

    # 3. Empirical GSE163812 XBP1s ddLFC validation vs CellGemma XBP1 KD across WT & 425S replicates
    de163 = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv").set_index("gene")
    de163["emp_xbp1_dd"] = de163["log2fc_xbp1_rescue_in_oi"] - de163["log2fc_xbp1_in_wt"]
    xbp_sub = all_df[(all_df["stage"] == "S3_Rep_CRISPR") & (all_df["pert_name"] == "XBP1")]
    if len(xbp_sub) == 8:
        oi_ids = [xbp_sub.loc[xbp_sub["context_id"] == f"425S_rep{i}", "run_id"].values[0] for i in range(1, 5)]
        wt_ids = [xbp_sub.loc[xbp_sub["context_id"] == f"WT_rep{i}", "run_id"].values[0] for i in range(1, 5)]
        rgenes = vecs[oi_ids[0]][0]
        cg_oi = np.vstack([vecs[rid][1] for rid in oi_ids]).mean(axis=0)
        cg_wt = np.vstack([vecs[rid][1] for rid in wt_ids]).mean(axis=0)
        cg_dd = cg_oi - cg_wt
        shared = [i for i, g in enumerate(rgenes) if g in de163.index]
        sg = [rgenes[i] for i in shared]
        emp_oi = de163.loc[sg, "log2fc_xbp1_rescue_in_oi"].values
        emp_wt = de163.loc[sg, "log2fc_xbp1_in_wt"].values
        emp_dd = de163.loc[sg, "emp_xbp1_dd"].values
        rho_oi, p_oi = stats.spearmanr(cg_oi[shared], emp_oi)
        rho_dd, p_dd = stats.spearmanr(cg_dd[shared], emp_dd)
        xbp_val = {
            "n_shared_genes": len(shared),
            "spearman_xbp1_kd_in_oi_vs_emp_xbp1s_oi": {"r": round(float(rho_oi), 4), "p": float(p_oi)},
            "spearman_cg_dd_vs_emp_xbp1s_dd": {"r": round(float(rho_dd), 4), "p": float(p_dd)},
        }
        (RES_DIR / "study3_empirical_xbp1_dd_validation.json").write_text(json.dumps(xbp_val, indent=2))
        print("\n=== Empirical GSE163812 XBP1s ddLFC Cross-Check ===")
        print(json.dumps(xbp_val, indent=2))

    # 4. Pairwise Double-KD Epistasis Analysis (COL1A1 + Modifier on 425S_mean)
    epi_rows = []
    if "S3_epiSingle_COL1A1" in vecs:
        rgenes, v_col = vecs["S3_epiSingle_COL1A1"]
        g2i_r = {g: i for i, g in enumerate(rgenes)}
        m_col = compute_steer(v_col, g2i_r)
        for mod in EPISTASIS_MODIFIERS:
            s_id = f"S3_epiSingle_{mod}"
            d_id = f"S3_epiDouble_COL1A1_{mod}"
            if s_id not in vecs or d_id not in vecs:
                continue
            _, v_mod = vecs[s_id]
            _, v_dbl = vecs[d_id]
            e_vec = v_dbl - (v_col + v_mod)
            m_mod = compute_steer(v_mod, g2i_r)
            m_dbl = compute_steer(v_dbl, g2i_r)
            m_epi = compute_steer(e_vec, g2i_r)

            epi_steer = float(m_dbl["raw_steer_score"] - (m_col["raw_steer_score"] + m_mod["raw_steer_score"]))
            epi_l2 = float(np.linalg.norm(e_vec))
            # Classify interaction
            if epi_steer > 0.025:
                iclass = "Synthetic Buffering / Rescue"
            elif epi_steer < -0.025:
                iclass = "Synthetic Exacerbation / Aggravation"
            else:
                iclass = "Near-Additive"

            top_e_up = np.argsort(e_vec)[::-1][:5]
            top_e_dn = np.argsort(e_vec)[:5]
            epi_rows.append({
                "modifier": mod,
                "single_col1a1_steer": round(m_col["raw_steer_score"], 5),
                "single_mod_steer": round(m_mod["raw_steer_score"], 5),
                "expected_add_steer": round(m_col["raw_steer_score"] + m_mod["raw_steer_score"], 5),
                "double_obs_steer": round(m_dbl["raw_steer_score"], 5),
                "epistasis_steer": round(epi_steer, 5),
                "epistasis_l2_norm": round(epi_l2, 4),
                "epistasis_folding_ecm": round(float(m_dbl["Folding_ECM_Up"] - (m_col["Folding_ECM_Up"] + m_mod["Folding_ECM_Up"])), 5),
                "epistasis_tgfb": round(float(m_dbl["TGFb_Fibrosis_Axis"] - (m_col["TGFb_Fibrosis_Axis"] + m_mod["TGFb_Fibrosis_Axis"])), 5),
                "epistasis_apop": round(float(m_dbl["Apoptotic_Inflamm_Axis"] - (m_col["Apoptotic_Inflamm_Axis"] + m_mod["Apoptotic_Inflamm_Axis"])), 5),
                "epistasis_class": iclass,
                "top_epistasis_up": "; ".join(f"{rgenes[i]}({e_vec[i]:+.3f})" for i in top_e_up if e_vec[i] > 0.05),
                "top_epistasis_dn": "; ".join(f"{rgenes[i]}({e_vec[i]:+.3f})" for i in top_e_dn if e_vec[i] < -0.05),
            })
        epi_df = pd.DataFrame(epi_rows).sort_values("epistasis_steer", ascending=False)
        epi_df.to_csv(RES_DIR / "study3_genetic_epistasis.csv", index=False)
        print("\n=== Study 3 Pairwise Genetic Epistasis (COL1A1 + Modifier) ===")
        print(epi_df[["modifier", "single_mod_steer", "expected_add_steer", "double_obs_steer", "epistasis_steer", "epistasis_apop", "epistasis_class"]].to_string(index=False))

    print("\n=== Study 3 Replicate Conditioning Summary ===")
    print(rep_df[["stage", "pert_name", "mean_steer_wt", "mean_steer_oi", "dd_steer", "welch_p_steer", "n_nom_p05_genes", "epistatic_regime"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "replicates", "blood", "epistasis", "analyze"], default="all")
    args = parser.parse_args()

    S3_CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "analyze":
        analyze()
        return

    runner = CellGemmaLocalRunner(load_llm=True)
    done = load_done()
    if args.stage in ("all", "replicates"):
        run_replicates(runner, done)
    if args.stage in ("all", "blood"):
        run_blood(runner, done)
    if args.stage in ("all", "epistasis"):
        run_epistasis(runner, done)
    analyze()


if __name__ == "__main__":
    main()
