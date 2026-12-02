"""Generate publication-grade figures for Study 3 (Disease-State Epistasis & Multi-Omic Triangulation).

Produces 4 vector PDF + 300-DPI PNG figures under manuscript/figures/:
  - s3_fig1_replicate_drug_epistasis
  - s3_fig2_cross_tissue_and_gene_dd
  - s3_fig3_genetic_epistasis_screen
  - s3_fig4_multiomic_triangulation
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
RES_DIR = BASE / "results"
FIG_DIR = BASE / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REGIME_COLORS = {
    "OI-Selective Rescue": "#1b9e77",
    "OI Sensitization / Vulnerability": "#d95f02",
    "OI Resistance / Buffering": "#7570b3",
    "Invariant Core Response": "#386cb0",
    "Moderate / Mixed Epistasis": "#666666",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf")


def fig1_replicate_drug_epistasis(rep_df: pd.DataFrame) -> None:
    drugs = rep_df[rep_df["stage"] == "S3_Rep_Drug"].sort_values("mean_steer_oi", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Paired WT vs OI biological replicate means +/- SD
    ax = axes[0]
    y = np.arange(len(drugs))
    ax.barh(y - 0.18, drugs["mean_steer_wt"], xerr=drugs["sd_steer_wt"], height=0.34, capsize=2.5,
            color="#9ecae1", edgecolor="#3182bd", linewidth=0.6, label="WT Control (n=4 reps)")
    ax.barh(y + 0.18, drugs["mean_steer_oi"], xerr=drugs["sd_steer_oi"], height=0.34, capsize=2.5,
            color="#1b9e77", alpha=0.88, label="OI 425S Patient (n=4 reps)")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(drugs["pert_name"], fontsize=8.5)
    ax.set_xlabel("OI Steering Score ($S_{\\mathrm{steer}}$, mean ± SD)")
    ax.set_title("A. Replicate-Level WT vs. OI Steering")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # Panel B: Epistatic Classification Plane (S_WT vs ddS = S_OI - S_WT)
    ax = axes[1]
    all_rep = rep_df[rep_df["stage"].isin(["S3_Rep_Drug", "S3_Rep_CRISPR"])].copy()
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    for reg, grp in all_rep.groupby("epistatic_regime"):
        ax.scatter(
            grp["mean_steer_wt"], grp["dd_steer"],
            s=75, color=REGIME_COLORS.get(reg, "#666666"),
            alpha=0.92, edgecolors="white", linewidths=0.7, label=reg,
        )
    ax.set_xlim(-0.16, 0.135)
    ax.set_ylim(-0.165, 0.33)
    custom_offsets = {
        "COL1A1 (KD)": (6, -4),
        "Panobinostat": (-55, 8),
        "Bortezomib": (-20, 8),
        "Ceapin-A7": (-10, 8),
        "Bardoxolone methyl": (-30, 8),
        "Raloxifene": (6, 8),
        "ISRIB": (-10, 8),
        "Carbamazepine": (-15, -14),
        "4-Phenylbutyrate": (-25, -14),
        "DDIT3 (KD)": (6, 6),
        "TGFBR1 (KD)": (6, -12),
        "XBP1 (KD)": (-35, 8),
    }
    for _, r in all_rep.iterrows():
        lbl = f"{r['pert_name']}" + (" (KD)" if r["stage"] == "S3_Rep_CRISPR" else "")
        dx, dy = custom_offsets.get(lbl, (5, 5))
        ax.annotate(lbl, xy=(r["mean_steer_wt"], r["dd_steer"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7,
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555", shrinkA=0, shrinkB=2))
    ax.set_xlabel("Baseline Steering in WT Fibroblasts ($S_{\\mathrm{WT}}$)")
    ax.set_ylabel("Disease Epistasis ($\\Delta\\Delta S = S_{\\mathrm{OI}} - S_{\\mathrm{WT}}$)")
    ax.set_title("B. Context-Conditioned Epistasis Regimes")
    ax.legend(frameon=True, fontsize=6.8, loc="center", bbox_to_anchor=(0.38, 0.66))

    # Panel C: Module ddLFC Heatmap across all replicate cohorts
    ax = axes[2]
    hm_df = rep_df.copy()
    hm_df["row_lbl"] = [
        f"{r['pert_name']} ({'Blood' if 'Blood' in r['stage'] else ('KD' if 'CRISPR' in r['stage'] else 'Drug')})"
        for _, r in hm_df.iterrows()
    ]
    hm = hm_df.set_index("row_lbl")[["dd_steer", "dd_folding_ecm", "dd_tgfb_fibrosis", "dd_apop_inflamm"]]
    hm.columns = ["dd Steer", "dd Folding/ECM", "dd TGFb", "dd Apop/Infl"]
    vmax = max(0.10, float(np.abs(hm.values).max()))
    im = ax.imshow(hm.values, cmap="PiYG", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(hm.columns, rotation=28, ha="right", fontsize=8)
    ax.set_yticks(range(len(hm)))
    ax.set_yticklabels(hm.index, fontsize=7.5)
    for i in range(len(hm)):
        for j in range(4):
            v = hm.values[i, j]
            col = "white" if abs(v) > 0.65 * vmax else "black"
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.5, color=col)
    ax.set_title("C. Disease-Conditioned $\\Delta\\Delta$ Module Shifts")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("OI − WT Residual Shift", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "s3_fig1_replicate_drug_epistasis")


def fig2_cross_tissue_and_gene_dd(all_df: pd.DataFrame, gene_dd: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Panel A: GSE160207 Blood individual donors vs GSE163812 Fibroblast replicates
    ax = axes[0]
    blood = all_df[all_df["stage"] == "S3_Blood_Cytokine"].copy()
    fib_kds = all_df[all_df["stage"] == "S3_Rep_CRISPR"].copy()

    groups = []
    labels = []
    cols = []
    for cy in ["TGFB1", "IL6"]:
        for grp, c in [("Blood_Ctrl", "#3182bd"), ("Blood_OI", "#e6550d")]:
            vals = blood.loc[(blood["pert_name"] == cy) & (blood["condition_group"] == grp), "raw_steer_score"].values
            groups.append(vals)
            labels.append(f"{cy}\n{'Ctrl (n=5)' if 'Ctrl' in grp else 'OI Blood (n=7)'}")
            cols.append(c)
    for g in ["XBP1", "TGFBR1", "DDIT3"]:
        for grp, c in [("WT", "#74c476"), ("OI_425S", "#8856a7")]:
            vals = fib_kds.loc[(fib_kds["pert_name"] == g) & (fib_kds["condition_group"] == grp), "raw_steer_score"].values
            groups.append(vals)
            labels.append(f"{g} KD\n{'WT (n=4)' if grp == 'WT' else '425S (n=4)'}")
            cols.append(c)

    x = np.arange(len(groups))
    bp = ax.boxplot(groups, positions=x, widths=0.55, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, (vals, c) in enumerate(zip(groups, cols)):
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=28, color=c, edgecolors="white", linewidths=0.5, zorder=3)
    ax.axhline(0, color="black", lw=0.7, ls="--")
    ax.axvline(3.5, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Steering Score ($S_{\\mathrm{steer}}$)")
    ax.set_title("A. Cross-Tissue Patient & Replicate Conditioning")

    # Panel B: Volcano of Drug dd_residual shifts (mean_oi - mean_wt vs -log10 p)
    ax = axes[1]
    d_dd = gene_dd[(gene_dd["stage"] == "S3_Rep_Drug") & gene_dd["pval"].notna()].copy()
    d_dd["neglog10p"] = -np.log10(np.clip(d_dd["pval"].values, 1e-12, 1.0))
    ax.axhline(-np.log10(0.05), color="gray", ls="--", lw=0.8, label="p = 0.05")
    ax.axvline(0, color="gray", ls=":", lw=0.8)

    top_pts = d_dd.assign(abs_dd=d_dd["dd_residual"].abs()).sort_values(["neglog10p", "abs_dd"], ascending=False)
    pos = d_dd[d_dd["dd_residual"] > 0]
    neg = d_dd[d_dd["dd_residual"] < 0]
    ax.scatter(pos["dd_residual"], pos["neglog10p"], s=32, color="#1b9e77", alpha=0.75, label="OI-Enriched $\\Delta\\Delta > 0$")
    ax.scatter(neg["dd_residual"], neg["neglog10p"], s=32, color="#d95f02", alpha=0.75, label="OI-Depleted $\\Delta\\Delta < 0$")
    labeled = set()
    volc_offsets = {
        "Ralo:H1-10": (6, -4),
        "Pano:CLIC4": (6, 4),
        "Ralo:BABAM2": (6, 4),
        "Pano:IGFBP5": (6, 5),
        "ISRI:MYL6": (-45, 6),
        "Bort:CYB5R3": (-45, 8),
        "Pano:GBF1": (6, 4),
        "Pano:H3-3B": (6, -8),
        "Pano:IGFBP3": (-40, -10),
        "Ralo:KIAA1958": (-68, 8),
        "Bard:EHBP1L1": (6, 6),
        "Pano:EGR1": (-52, -10),
        "Bard:NUMA1": (6, -10),
        "Carb:SBF1": (-48, -10),
    }
    for _, r in top_pts.head(14).iterrows():
        key = f"{r['pert_name'][:4]}:{r['gene']}"
        if key in labeled:
            continue
        labeled.add(key)
        dx, dy = volc_offsets.get(key, (5, 4))
        ax.annotate(key, xy=(r["dd_residual"], r["neglog10p"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.5,
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555", shrinkA=0, shrinkB=2))
    ax.set_xlim(-0.65, 0.68)
    ax.set_xlabel("Gene-Level Epistasis ($\\Delta\\Delta_{\\mathrm{residual}} = \\mathrm{OI} - \\mathrm{WT}$)")
    ax.set_ylabel("$-\\log_{10}(\\mathrm{Welch }\\, p)$ across Replicates")
    ax.set_title("B. Gene-Level Drug Epistasis Volcano (All 8 Drugs)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "s3_fig2_cross_tissue_and_gene_dd")


def fig3_genetic_epistasis_screen(epi_df: pd.DataFrame) -> None:
    df = epi_df.sort_values("epistasis_steer", ascending=True).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel A: Ranked Epistasis Scores (COL1A1 + Modifier)
    ax = axes[0]
    c_map = {
        "Synthetic Buffering / Rescue": "#1b9e77",
        "Near-Additive": "#7f8c8d",
        "Synthetic Exacerbation / Aggravation": "#d95f02",
    }
    colors = [c_map.get(c, "#7f8c8d") for c in df["epistasis_class"]]
    ax.barh(df["modifier"], df["epistasis_steer"], color=colors, alpha=0.9)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(0.025, color="#1b9e77", ls=":", lw=0.8)
    ax.axvline(-0.025, color="#d95f02", ls=":", lw=0.8)
    ax.set_xlabel("Epistasis Deviation ($E_{\\mathrm{steer}} = S_{\\mathrm{AB}} - [S_{\\mathrm{A}} + S_{\\mathrm{B}}]$)")
    ax.set_title("A. Pairwise COL1A1 + Modifier Epistasis Screen (425S)")
    leg = [plt.Rectangle((0, 0), 1, 1, color=v, label=k) for k, v in c_map.items()]
    ax.legend(handles=leg, frameon=False, fontsize=7.5, loc="upper left")

    # Panel B: Module Epistasis & Single vs Double Heatmap
    ax = axes[1]
    hm = df.set_index("modifier")[["single_mod_steer", "double_obs_steer", "epistasis_steer", "epistasis_folding_ecm", "epistasis_tgfb", "epistasis_apop"]].iloc[::-1]
    hm.columns = ["Single Mod", "Double Obs", "E_steer", "E_Fold/ECM", "E_TGFb", "E_Apop"]
    vmax = max(0.12, float(np.abs(hm.values).max()))
    im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(6))
    ax.set_xticklabels(hm.columns, rotation=28, ha="right", fontsize=8)
    ax.set_yticks(range(len(hm)))
    ax.set_yticklabels(hm.index, fontsize=8)
    for i in range(len(hm)):
        for j in range(6):
            v = hm.values[i, j]
            col = "white" if abs(v) > 0.65 * vmax else "black"
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.5, color=col)
    ax.set_title("B. Epistatic Module Decomposition Matrix")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Residual Shift / Epistasis", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "s3_fig3_genetic_epistasis_screen")


def fig4_multiomic_triangulation(tri_df: pd.DataFrame) -> None:
    net = pd.read_csv(DATA_DIR / "study3_string_network.tsv", sep="\t")
    G = nx.Graph()
    for _, r in net.iterrows():
        G.add_edge(str(r["preferredName_A"]), str(r["preferredName_B"]), weight=float(r["score"]))

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))

    # Panel A: STRING PPI Network Topology colored by Role / Epistasis
    ax = axes[0]
    tri_map = tri_df.set_index("gene").to_dict("index")
    causative = {"COL1A1", "COL1A2", "CRTAP", "P3H1", "SERPINH1", "FKBP10", "KDELR2"}
    pos = nx.spring_layout(G, seed=42, k=0.65, iterations=80)

    edges = G.edges(data=True)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, width=[max(0.6, d["weight"] * 2.2) for _, _, d in edges], edge_color="#95a5a6")

    pr = nx.pagerank(G, weight="weight")
    node_colors, node_sizes = [], []
    for n in G.nodes():
        if n in causative:
            node_colors.append("#2c3e50")
        elif n in tri_map:
            es = tri_map[n].get("epistasis_steer", 0.0)
            if pd.isna(es):
                node_colors.append("#386cb0")
            elif es > 0.025:
                node_colors.append("#1b9e77")
            elif es < -0.025:
                node_colors.append("#d95f02")
            else:
                node_colors.append("#7570b3")
        else:
            node_colors.append("#bdc3c7")
        node_sizes.append(220 + 4800 * pr.get(n, 0.03))

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, alpha=0.92, edgecolors="white", linewidths=1.0)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_weight="bold")
    leg_nodes = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2c3e50", markersize=8, label="Causative OI Matrix/ER"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1b9e77", markersize=8, label="Synthetic Buffering Modifier"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7570b3", markersize=8, label="Near-Additive Modifier"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d95f02", markersize=8, label="Synthetic Exacerbation Modifier"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#bdc3c7", markersize=8, label="STRING Neighborhood Hub"),
    ]
    ax.legend(handles=leg_nodes, frameon=False, fontsize=7, loc="lower left")
    ax.set_title("A. Human OI STRING PPI Network (Weighted PageRank)")
    ax.axis("off")

    # Panel B: Multi-Omic Triangulation (STRING PageRank vs TERCELOI Clinical Trial LFC, colored by Epistasis)
    ax = axes[1]
    tdf = tri_df[tri_df["gene"] != "COL1A1"].dropna(subset=["terceloi_lfc"]).copy()
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    sc = ax.scatter(
        tdf["string_pagerank"], tdf["terceloi_lfc"],
        c=tdf["epistasis_steer"], cmap="PiYG", vmin=-0.45, vmax=0.45,
        s=90 + 140 * tdf["sm_tractable"].astype(float),
        edgecolors="black", linewidths=0.7, alpha=0.92,
    )
    tri_offsets = {
        "DDIT3": (6, 6),
        "TGFBR1": (6, 4),
        "SERPINE1": (6, -4),
        "IL6": (-22, 6),
        "SMAD3": (-38, -8),
        "XBP1": (6, -8),
        "ERN1": (-32, 6),
        "EIF2AK3": (6, 6),
        "HDAC1": (-34, -8),
        "TNFSF11": (6, -6),
        "SFRP1": (6, 5),
        "GPX4": (6, -8),
    }
    for _, r in tdf.iterrows():
        dx, dy = tri_offsets.get(r["gene"], (5, 4))
        lbl = f"{r['gene']}*" if pd.notna(r["terceloi_pval"]) and r["terceloi_pval"] < 0.05 else r["gene"]
        ax.annotate(lbl, xy=(r["string_pagerank"], r["terceloi_lfc"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555", shrinkA=0, shrinkB=2))
    ax.set_xlim(0.008, 0.063)
    ax.set_ylim(-0.31, 0.22)
    ax.set_xlabel("STRING PPI Network Importance (Weighted PageRank)")
    ax.set_ylabel("GSE157587 TERCELOI Clinical Trial Shift ($\\Delta\\log_2\\mathrm{FC}$)")
    ax.set_title("B. PPI Centrality × TERCELOI MSC Rescue (* p < 0.05) × Epistasis")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("COL1A1 + Modifier Epistasis ($E_{\\mathrm{steer}}$)", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "s3_fig4_multiomic_triangulation")


def main() -> None:
    rep_df = pd.read_csv(RES_DIR / "study3_replicate_epistasis_summary.csv")
    all_df = pd.read_csv(RES_DIR / "study3_all_runs.csv")
    gene_dd = pd.read_csv(RES_DIR / "study3_gene_level_dd_shifts.csv")
    epi_df = pd.read_csv(RES_DIR / "study3_genetic_epistasis.csv")
    tri_df = pd.read_csv(RES_DIR / "study3_multiomic_triangulation.csv")

    fig1_replicate_drug_epistasis(rep_df)
    fig2_cross_tissue_and_gene_dd(all_df, gene_dd)
    fig3_genetic_epistasis_screen(epi_df)
    fig4_multiomic_triangulation(tri_df)


if __name__ == "__main__":
    main()
