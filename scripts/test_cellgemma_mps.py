"""Smoke test and benchmark for CellGemma E4B on Apple Silicon MPS."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from cellgemma_oi_core import (
    CellGemmaLocalRunner,
    format_crispr_perturbation,
    format_cytokine_perturbation,
    format_drug_perturbation,
)


def main() -> None:
    t0 = time.perf_counter()
    runner = CellGemmaLocalRunner(load_llm=True)
    print(f"Loaded CellGemma on {runner.device} ({runner.dtype}) in {time.perf_counter() - t0:.2f}s")

    # 1. Built-in Tahoe Panobinostat sanity check (greedy, max_new_tokens=256)
    genes, ctrl, base, cid = runner.get_builtin_control("tahoe", 0)
    p_pano = format_drug_perturbation(
        "Panobinostat",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        0.5,
    )
    res_pano = runner.predict("tahoe", p_pano, genes, ctrl, base, temperature=0.0, max_new_tokens=256)
    print("\n[Test 1] Tahoe Panobinostat (cell 0):", res_pano["gen_meta"])
    print("  Up (top 15):", res_pano["up_genes"][:15])
    print("  Down (top 15):", res_pano["down_genes"][:15])

    # 2. Custom GSE163812 WT human fibroblast baseline + TGFB1 cytokine (parse decoder, target_sum=1543)
    geo_base = pd.read_csv(
        "/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies/data/geo_oi/GSE163812_baseline_profiles.csv"
    )
    wt_map = dict(zip(geo_base["gene"], geo_base["wt_fibroblast_raw_mean"]))
    genes_p, ctrl_p, base_p = runner.build_custom_control("parse", wt_map, target_sum=1543.0)
    p_tgfb = format_cytokine_perturbation("TGFB1", runner.kg)
    res_tgfb = runner.predict("parse", p_tgfb, genes_p, ctrl_p, base_p, temperature=0.0, max_new_tokens=256)
    print("\n[Test 2] GSE163812 WT fibroblast + TGFB1 (parse):", res_tgfb["gen_meta"])
    print("  Up (top 15):", res_tgfb["up_genes"][:15])
    print("  Down (top 15):", res_tgfb["down_genes"][:15])

    # 3. Custom GSE163812 WT human fibroblast baseline + COL1A1 knockdown (rpe1 decoder)
    genes_r, ctrl_r, base_r = runner.build_custom_control("rpe1", wt_map, target_sum=1543.0)
    p_col = format_crispr_perturbation("COL1A1", runner.kg)
    res_col = runner.predict("rpe1", p_col, genes_r, ctrl_r, base_r, temperature=0.0, max_new_tokens=256)
    print("\n[Test 3] GSE163812 WT fibroblast + COL1A1 KD (rpe1):", res_col["gen_meta"])
    print("  Up (top 15):", res_col["up_genes"][:15])
    print("  Down (top 15):", res_col["down_genes"][:15])


if __name__ == "__main__":
    main()
