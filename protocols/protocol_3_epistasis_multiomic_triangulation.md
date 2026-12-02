# Protocol 3: Disease-State-Conditioned Epistasis & Multi-Omic Triangulation in Osteogenesis Imperfecta

**Project Root:** `/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies`  
**Author / Investigator:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Foundation Model:** `google/cellgemma-e4b` (Apache 2.0, Gemma 4 E4B backbone)

---

## 1. Scientific Rationale & Cross-Field Hypothesis

A foundational blind spot in conventional drug screening is assuming a drug or gene knockout has the **same transcriptional effect in a healthy cell as in a mutant diseased cell**. In reality, ER-stressed `COL1A1`-mutant OI fibroblasts and osteoblasts exist in an altered regulatory attractor (elevated `TGFBR1`/`SMAD3`, `SFRP1`, `IL6`, depleted `P4HB`/`RUNX2`) that rewires drug sensitivity (**context-conditioned epistasis**).

**Protocol 3** exploits CellGemma's explicit conditioning on the input cell sentence (`Source:`) to directly compute **differential disease-vs-healthy drug & genetic response tensors**:
$$\Delta\Delta\text{LFC}_{p} = \text{LFC}_{p}(\text{OI Baseline}) - \text{LFC}_{p}(\text{WT Healthy Baseline})$$
across three distinct biological tissues/contexts (`GSE163812` fibroblasts, `GSE160207` whole blood/immune, and `GSE157587` TERCELOI pediatric OI MSCs), then triangulates these context-dependent CellGemma predictions with **Open Targets genetics**, **STRING physical/functional PPIs**, **Reactome pathways**, and **ChEMBL target bioactivity** to uncover **synthetic-rescue genetic modifiers** and **OI-selective drugs** that spare healthy tissue.

---

## 2. Environment & Prerequisites

- Reuse `.venv` (`torch` MPS with `attn_implementation="eager"` and `dtype=torch.bfloat16`, `transformers`, `rdkit`, `scipy`, `pandas`, `networkx`, `matplotlib`, `seaborn`) and `scripts/cellgemma_oi_core.py`.
- Ensure GEO cohorts (`GSE163812`, `GSE160207`, `GSE157587`) and PubChem-verified drug library (`data/oi_drug_library.csv`) are present.
- Note on calibration: Because paired $\Delta\Delta\text{LFC} = \text{LFC}_{\text{OI}} - \text{LFC}_{\text{WT}}$ subtracts the WT baseline drug response, it naturally cancels shared non-specific perturbation shifts; verify residual mean-centering separately for single-context genetic epistasis runs.
- Ensure `uv` and `.licenses/` files are configured for Open Targets, STRING, Reactome, ChEMBL, and PubMed.

---

## 3. Step-by-Step Execution Pipeline

### Step 3.1 — Paired Healthy vs. OI Conditioning (`WT` vs. `425S` & `Blood Ctrl` vs. `Blood OI`)
1. Construct paired baseline cell profiles from individual biological replicates in **`GSE163812`** (4 WT replicates vs. 4 `COL1A1` G425S OI patient replicates) and **`GSE160207`** (5 healthy donors vs. 7 OI patients across Types I, III, IV).
2. Normalize each replicate identically (`target_sum=1543.0` for `tahoe`/`rpe1` single-cell decoders; `target_sum=1543.0` for `parse` PBMC cytokine decoder) + `log1p`.
3. Select 20 high-priority drugs (across ER chaperones, TGF-$\beta$ inhibitors, epigenetic modifiers, bone anabolics, senolytics, redox/ferroptosis agents) and 15 genetic knockdowns (`COL1A1`, `COL1A2`, `CRTAP`, `P3H1`, `SERPINH1`, `FKBP10`, `KDELR2`, `XBP1`, `ERN1`, `EIF2AK3`, `ATF4`, `DDIT3`, `TGFBR1`, `SMAD3`, `SFRP1`).

### Step 3.2 — Quantify Disease-Conditioned Drug Epistasis ($\Delta\Delta\text{LFC}$)
- Run CellGemma on **all 4 WT fibroblast replicates** and **all 4 OI `425S` fibroblast replicates** for each perturbation (providing biological-replicate variance and paired $t$-tests/FDR on $\Delta\Delta\text{LFC}$!).
- Classify genes and drugs into four epistatic regimes:
  1. **OI-Selective Rescue ($\Delta\Delta\text{LFC}$ beneficial only in OI):** Safe therapeutic window sparing WT fibroblasts.
  2. **OI Resistance / Buffering:** Drug loses efficacy in the OI ER-stressed state (explaining translational failures).
  3. **OI Sensitization / Vulnerability:** Drug triggers toxicity/apoptosis selectively in OI cells (contraindication flags!).
  4. **Invariant Core Response:** Context-independent pharmacodynamic markers.

### Step 3.3 — Combinatorial Genetic Epistasis Screen (Double Knockdowns)
Test pairwise CRISPR perturbations in CellGemma (`Gene knockdown: COL1A1` + `Gene knockdown: <Modifier>`) for 12 candidate second-site modifiers (`TGFBR1`, `SMAD3`, `SERPINE1`, `DDIT3`, `EIF2AK3`, `ERN1`, `XBP1`, `SFRP1`, `HDAC1`, `GPX4`, `IL6`, `TNFSF11`) to map **genetic buffering vs. synthetic lethality/exacerbation** relative to single knockdowns ($\text{Epistasis} = \Delta_{\text{AB}} - (\Delta_A + \Delta_B)$).

### Step 3.4 — Multi-Omic Triangulation (`Open Targets` $\times$ `STRING` $\times$ `Reactome` $\times$ `ChEMBL`)
1. Pull all Open Targets `MONDO_0019019` targets, tractability buckets (small molecule, antibody, PROTAC), and safety liabilities (`get-target-druggability`).
2. Construct a **human OI PPI network (`STRING`, taxon `9606`)** seeded with causative OI genes + top CellGemma epistatic modifiers, and compute shortest paths, betweenness centrality, and PageRank over $\Delta\Delta\text{LFC}$-weighted nodes.
3. Run **Reactome** pathway enrichment on epistatic gene sets (FDR < 0.05) and map top modifier hubs to approved/clinical **ChEMBL** modulators (`IC50`/`Ki` $\le$ 1 $\mu$M).
4. Cross-check whether top predicted epistatic modifiers overlap genes dynamically rescued in the **`GSE157587` TERCELOI pediatric clinical trial**.

### Step 3.5 — Verification & Packaging
- Generate figures (paired $\Delta\Delta\text{LFC}$ volcano/scatter plots, replicate-variance heatmaps, genetic epistasis interaction matrices, PPI/Reactome triangulation networks).
- Write complete **LaTeX manuscript** (`manuscript/study3_oi_epistasis_triangulation.tex`, Author: Garrett M. Gloeb, University of Nebraska Medical Center) and package `data/`, `scripts/`, `results/`, `manuscript/` into `study3_oi_epistasis_triangulation_github.zip`.
