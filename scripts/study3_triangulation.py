"""Study 3 Step 3.4: Multi-Omic Triangulation (Open Targets x STRING PPI x Reactome x ChEMBL x TERCELOI).

Computes NetworkX topological metrics (degree, betweenness centrality, PageRank, shortest path
to causative COL1A1/prolyl-3-hydroxylation module), integrates Open Targets MONDO_0019019
association scores/tractability/safety, maps ChEMBL sub-uM clinical/tool modulators, checks
overlap with the GSE157587 TERCELOI clinical trial and GSE163812 empirical OI/XBP1s shifts,
and executes Reactome overrepresentation analysis on disease-conditioned epistatic gene sets.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
GEO_DIR = DATA_DIR / "geo_oi"
RES_DIR = BASE / "results"
UV_BIN = os.path.expanduser("~/.local/bin/uv")
REACTOME_SCRIPT = Path("/Users/garrettgloeb/.gemini/config/plugins/structural-biology/skills/reactome_database/scripts/reactome_analysis.py")

CAUSATIVE_OI_SEEDS = ["COL1A1", "COL1A2", "CRTAP", "P3H1", "SERPINH1", "FKBP10", "KDELR2"]
MODIFIER_NODES = [
    "TGFBR1", "SMAD3", "SERPINE1", "DDIT3", "EIF2AK3", "ERN1",
    "XBP1", "SFRP1", "HDAC1", "GPX4", "IL6", "TNFSF11",
]
CHEMBL_MAP = {
    "TGFBR1": "CHEMBL4439",
    "HDAC1": "CHEMBL325",
    "EIF2AK3": "CHEMBL6030",
    "ERN1": "CHEMBL1163101",
    "SERPINE1": "CHEMBL3475",
    "GPX4": "CHEMBL4295754",
    "SMAD3": "CHEMBL1293258",
}


def load_ot_scores() -> dict[str, float]:
    scores = {}
    for fp in ("study3_ot_targets.json", "opentargets_oi_targets.json"):
        p = DATA_DIR / fp
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rows = d.get("disease", {}).get("associatedTargets", {}).get("rows", [])
        for r in rows:
            sym = r.get("target", {}).get("approvedSymbol")
            if sym and sym not in scores:
                scores[sym] = float(r.get("score", 0.0))
    return scores


def main() -> None:
    # 1. Build STRING human PPI NetworkX graph
    net = pd.read_csv(DATA_DIR / "study3_string_network.tsv", sep="\t")
    G = nx.Graph()
    for _, row in net.iterrows():
        a = str(row["preferredName_A"])
        b = str(row["preferredName_B"])
        w = float(row["score"])
        G.add_edge(a, b, weight=w, distance=1.0 / max(w, 1e-3))

    deg_c = nx.degree_centrality(G)
    bet_c = nx.betweenness_centrality(G, weight="distance")
    pr = nx.pagerank(G, weight="weight")

    # 2. Load Open Targets druggability & association scores
    ot_scores = load_ot_scores()
    drug_meta = {
        r["symbol"]: r
        for r in json.loads((DATA_DIR / "study3_ot_druggability.json").read_text())
    }

    # 3. Load ChEMBL clinical/sub-uM modulators
    chembl_data = json.loads((DATA_DIR / "study3_chembl_modulators.json").read_text())

    # 4. Load empirical human cohorts: GSE163812 & GSE157587 TERCELOI
    de163 = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv").set_index("gene")
    de157 = pd.read_csv(GEO_DIR / "GSE157587_de_summary.csv").set_index("gene")

    # 5. Load CellGemma Study 3 genetic epistasis scores
    epi_path = RES_DIR / "study3_genetic_epistasis.csv"
    epi_df = pd.read_csv(epi_path).set_index("modifier") if epi_path.exists() else pd.DataFrame()

    rows = []
    for sym in ["COL1A1"] + MODIFIER_NODES:
        sp_col1a1 = nx.shortest_path_length(G, sym, "COL1A1") if (sym in G and "COL1A1" in G and nx.has_path(G, sym, "COL1A1")) else -1
        dm = drug_meta.get(sym, {})
        tr = dm.get("tractability", [])
        sm_tract = any(t.startswith("SM:Approved") or t.startswith("SM:Advanced") or t.startswith("SM:High-Quality Ligand") for t in tr)
        ab_tract = any(t.startswith("AB:Approved") for t in tr)

        tid = CHEMBL_MAP.get(sym)
        cb = chembl_data.get(tid, {}) if tid else {}
        mechs = cb.get("mechanisms", [])
        acts = cb.get("activities", [])
        best_cmpd = ""
        if mechs:
            best_cmpd = f"{mechs[0][0]} (Phase {mechs[0][2]}: {mechs[0][1]})"
        elif acts:
            best_cmpd = f"{acts[0][0]} ({acts[0][1] or 'tool'}, IC50={acts[0][2]:.1f} nM)"

        lfc_oi = float(de163.loc[sym, "log2fc_oi_vs_wt"]) if sym in de163.index else np.nan
        lfc_xbp = float(de163.loc[sym, "log2fc_xbp1_rescue_in_oi"]) if sym in de163.index else np.nan
        lfc_terc = float(de157.loc[sym, "delta_terceloi_v2_vs_basal"]) if sym in de157.index else np.nan
        p_terc = float(de157.loc[sym, "pval_terceloi_paired"]) if sym in de157.index else np.nan

        epi_steer = float(epi_df.loc[sym, "epistasis_steer"]) if (len(epi_df) > 0 and sym in epi_df.index) else np.nan
        epi_cls = str(epi_df.loc[sym, "epistasis_class"]) if (len(epi_df) > 0 and sym in epi_df.index) else "Causative_Anchor"

        rows.append({
            "gene": sym,
            "ot_oi_score": round(ot_scores.get(sym, 0.0), 4),
            "ot_safety_liabilities": int(dm.get("n_safety_liab", 0)),
            "sm_tractable": sm_tract,
            "ab_approved": ab_tract,
            "string_degree": int(G.degree[sym]) if sym in G else 0,
            "string_betweenness": round(float(bet_c.get(sym, 0.0)), 4),
            "string_pagerank": round(float(pr.get(sym, 0.0)), 4),
            "shortest_path_col1a1": sp_col1a1,
            "epistasis_steer": round(epi_steer, 5) if np.isfinite(epi_steer) else np.nan,
            "epistasis_class": epi_cls,
            "gse163812_oi_lfc": round(lfc_oi, 3) if np.isfinite(lfc_oi) else np.nan,
            "gse163812_xbp1s_lfc": round(lfc_xbp, 3) if np.isfinite(lfc_xbp) else np.nan,
            "terceloi_lfc": round(lfc_terc, 3) if np.isfinite(lfc_terc) else np.nan,
            "terceloi_pval": round(p_terc, 4) if np.isfinite(p_terc) else np.nan,
            "chembl_top_modulator": best_cmpd,
        })

    tri_df = pd.DataFrame(rows).sort_values(["epistasis_steer", "string_pagerank"], ascending=[False, False], na_position="last")
    tri_df.to_csv(RES_DIR / "study3_multiomic_triangulation.csv", index=False)
    print("\n=== Study 3 Multi-Omic Triangulation Summary ===")
    print(tri_df[["gene", "ot_oi_score", "string_degree", "string_pagerank", "epistasis_steer", "epistasis_class", "terceloi_lfc", "terceloi_pval"]].to_string(index=False))

    # 6. Reactome Enrichment on Drug-Conditioned Epistasis Genes (p < 0.05 or |dd| > 0.15)
    dd_path = RES_DIR / "study3_gene_level_dd_shifts.csv"
    if dd_path.exists():
        dd_df = pd.read_csv(dd_path)
        drug_dd = dd_df[dd_df["stage"] == "S3_Rep_Drug"]
        oi_up_genes = sorted(drug_dd.loc[drug_dd["dd_residual"] > 0.15, "gene"].unique().tolist())
        oi_dn_genes = sorted(drug_dd.loc[drug_dd["dd_residual"] < -0.15, "gene"].unique().tolist())
        up_file = RES_DIR / "study3_dd_oi_enriched_genes.txt"
        dn_file = RES_DIR / "study3_dd_oi_depleted_genes.txt"
        up_file.write_text("\n".join(oi_up_genes))
        dn_file.write_text("\n".join(oi_dn_genes))
        if len(oi_up_genes) >= 5:
            subprocess.run([UV_BIN, "run", str(REACTOME_SCRIPT), "analyze", "--file", str(up_file), "--fdr", "0.05", "--output", str(RES_DIR / "study3_reactome_dd_up.json")], check=False)
        if len(oi_dn_genes) >= 5:
            subprocess.run([UV_BIN, "run", str(REACTOME_SCRIPT), "analyze", "--file", str(dn_file), "--fdr", "0.05", "--output", str(RES_DIR / "study3_reactome_dd_dn.json")], check=False)
        for fn in ("study3_reactome_dd_up.json", "study3_reactome_dd_dn.json"):
            p = RES_DIR / fn
            if p.exists():
                pws = json.loads(p.read_text()).get("pathways", [])
                print(f"\n=== {fn}: {len(pws)} sig pathways (FDR < 0.05) ===")
                for pw in pws[:8]:
                    ent = pw.get("entities", {})
                    print(f"  {pw.get('stId')}: {pw.get('name')[:60]:60s} | fdr={ent.get('fdr',1):.2e} | {ent.get('found')}/{ent.get('total')}")


if __name__ == "__main__":
    main()
