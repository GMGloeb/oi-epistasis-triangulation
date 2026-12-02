# CellGemma Cross-Field Osteogenesis Imperfecta (OI) Discovery Suite

**Author:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Foundation Model:** [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache 2.0, Gemma 4 E4B)

## Overview

This repository houses executable protocols, reproducible Apple Silicon (`arm64` MPS) inference pipelines, empirical human Osteogenesis Imperfecta (OI) transcriptomic benchmarks, PubChem/RDKit-verified chemical libraries, and LaTeX manuscripts investigating cross-field therapeutic insights for OI using **CellGemma**.

### Protocols (`protocols/`)
1. [Protocol 1: Cross-Modality Phenocopy & Rescue (`CRISPR` ↔ `SMILES` ↔ `Cytokines`)](protocols/protocol_1_cross_modality_phenocopy_rescue.md)
2. [Protocol 2: Targeted Transcriptional Steering (Chaperone, ECM Maturation & Osteo-Immune Engineering)](protocols/protocol_2_targeted_transcriptional_steering.md)
3. [Protocol 3: Disease-State-Conditioned Epistasis & Multi-Omic Triangulation](protocols/protocol_3_epistasis_multiomic_triangulation.md)
4. [Protocol 4: HDAC Isoform Deconvolution, 3D Structural Binding Physics, Cross-Genotype Generalization, and Preclinical Safety Triage](protocols/protocol_4_isoform_structural_safety.md)

### Repository Layout
- `protocols/` — Self-contained Markdown protocols executable by any fresh agent or researcher.
- `scripts/` — Core CellGemma MPS engine (`cellgemma_oi_core.py`), GEO preprocessing (`prepare_geo_oi.py`), PubChem/RDKit library builder (`build_oi_drug_library.py`), and study runners (`run_study1_cross_modality.py`, etc.).
- `data/` — Preprocessed NCBI GEO human OI cohorts (`GSE163812`, `GSE160207`, `GSE157587`), PubChem-verified drug library (`oi_drug_library.csv`), and Open Targets / Reactome / STRING / PubMed triangulation outputs.
- `results/` — Checkpointed CellGemma predictions, continuous `ExpressionDecoder` residual/LFC matrices, and cross-modality scoring tables/figures.
- `manuscript/` — Publication-ready LaTeX manuscripts and figures.
