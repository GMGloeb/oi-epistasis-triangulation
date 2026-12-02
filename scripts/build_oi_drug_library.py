"""Build and verify a 48-compound cross-field Osteogenesis Imperfecta (OI) drug library via PubChem + RDKit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cellgemma_oi_core import canonicalize_smiles

BASE_DIR = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
PUBCHEM_SCRIPT = Path(
    "/Users/garrettgloeb/.gemini/config/plugins/chemistry/skills/pubchem_database/scripts/pubchem_api.py"
)
UV_BIN = os.path.expanduser("~/.local/bin/uv")

COMPOUNDS = [
    # (display_name, pubchem_query, cross_field_class, field_origin, mechanism, default_conc_um, oi_prior_status)
    ("4-Phenylbutyrate", "4-phenylbutyric acid", "ER_Chaperone_UPR", "Cystic Fibrosis / Urea Cycle", "Chemical chaperone & mild HDACi; relieves ER procollagen retention", 500.0, "Positive_Control_Known_OI"),
    ("TUDCA", "tauroursodeoxycholic acid", "ER_Chaperone_UPR", "Hepatology / Neurodegeneration", "Hydrophilic bile acid chaperone; attenuates ER stress & UPR", 100.0, "Known_Preclinical_Chaperone"),
    ("ISRIB", "ISRIB", "ER_Chaperone_UPR", "Neurobiology / Memory", "eIF2B activator; reverses eIF2alpha-P translational arrest (ISR)", 0.5, "Novel_OI_Hypothesis"),
    ("Salubrinal", "salubrinal", "ER_Chaperone_UPR", "Cell Stress Biology", "eIF2alpha dephosphorylation inhibitor; modulates osteoblastogenesis", 10.0, "Mechanistic_Probe"),
    ("Guanabenz", "guanabenz", "ER_Chaperone_UPR", "Cardiology -> Proteostasis", "Alpha2-agonist / PPP1R15A (GADD34) ISR modulator", 10.0, "Novel_OI_Repurposing"),
    ("Sephin1", "sephin1", "ER_Chaperone_UPR", "Neurodegeneration (CMT1B/ALS)", "Selective PPP1R15A holophosphatase inhibitor; proteostasis buffer", 10.0, "Novel_OI_Repurposing"),
    ("Azoramide", "azoramide", "ER_Chaperone_UPR", "Metabolic / Beta-Cell Folding", "Improves ER protein-folding capacity and activates chaperone response", 10.0, "Novel_OI_Repurposing"),
    ("KIRA6", "KIRA6", "ER_Chaperone_UPR", "Diabetes / Retinal Degeneration", "IRE1alpha kinase/RNase inhibitor; prevents hyper-UPR apoptosis", 1.0, "Novel_OI_Hypothesis"),
    ("4u8C", "4u8C", "ER_Chaperone_UPR", "Secretory Cell Biology", "Selective IRE1alpha RNase inhibitor; blocks XBP1 splicing", 10.0, "Negative_Mechanistic_Probe"),
    ("Ceapin-A7", "ceapin-A7", "ER_Chaperone_UPR", "Virology / UPR Biology", "Selective ATF6alpha trafficking inhibitor", 5.0, "Mechanistic_Probe"),

    ("Rapamycin", "sirolimus", "Autophagy_Proteostasis", "Transplant / Aging", "mTORC1 inhibitor; induces ER-phagy & autophagy clearance of mutant collagen", 0.5, "Known_Preclinical_OI"),
    ("Everolimus", "everolimus", "Autophagy_Proteostasis", "Oncology / Transplant", "Oral mTORC1 inhibitor; autophagy enhancer", 0.5, "Repurposing_Candidate"),
    ("Carbamazepine", "carbamazepine", "Autophagy_Proteostasis", "Neurology -> Alpha1-Antitrypsin", "Autophagy inducer clearing ER-retained misfolded polymers", 25.0, "Cross_Collagenopathy_Candidate"),
    ("Bortezomib", "bortezomib", "Autophagy_Proteostasis", "Multiple Myeloma", "26S proteasome inhibitor; tested for osteoblast anabolic/ERAD modulation", 0.05, "Known_Preclinical_OI"),
    ("Ixazomib", "ixazomib", "Autophagy_Proteostasis", "Multiple Myeloma", "Oral reversible 20S proteasome inhibitor", 0.1, "Novel_OI_Repurposing"),
    ("Celastrol", "celastrol", "Autophagy_Proteostasis", "Inflammation / HSF1", "HSF1/HSP70 chaperone inducer & NF-kB inhibitor", 0.5, "Novel_OI_Repurposing"),
    ("Tanespimycin", "tanespimycin", "Autophagy_Proteostasis", "Oncology (HSP90)", "HSP90 inhibitor; triggers compensatory HSF1 chaperone induction", 0.5, "Mechanistic_Probe"),
    ("Luminespib", "luminespib", "Autophagy_Proteostasis", "Oncology (HSP90)", "Second-gen HSP90 inhibitor; proteostasis stress rewirer", 0.2, "Mechanistic_Probe"),

    ("Losartan", "losartan", "TGFb_Fibrosis_RAAS", "Cardiology -> Marfan/OI", "AT1R antagonist; attenuates hyperactive TGF-beta/SMAD signaling", 10.0, "Positive_Control_Clinical_OI"),
    ("Telmisartan", "telmisartan", "TGFb_Fibrosis_RAAS", "Cardiology / Metabolic", "AT1R blocker + partial PPARgamma agonist", 10.0, "Novel_OI_Repurposing"),
    ("Galunisertib", "galunisertib", "TGFb_Fibrosis_RAAS", "Oncology / Fibrosis", "Selective TGFBR1 (ALK5) kinase inhibitor", 2.0, "Mechanistic_TGFb_Control"),
    ("SB-431542", "SB-431542", "TGFb_Fibrosis_RAAS", "Stem Cell / Fibrosis", "Potent ALK4/5/7 (TGFBR1) kinase inhibitor", 5.0, "Mechanistic_TGFb_Control"),
    ("Pirfenidone", "pirfenidone", "TGFb_Fibrosis_RAAS", "Idiopathic Pulmonary Fibrosis", "Antifibrotic; suppresses TGF-beta, TNF, and pro-fibrotic ECM remodeling", 100.0, "Novel_OI_Repurposing"),
    ("Nintedanib", "nintedanib", "TGFb_Fibrosis_RAAS", "Idiopathic Pulmonary Fibrosis", "Triple FGFR/PDGFR/VEGFR antifibrotic kinase inhibitor", 1.0, "Novel_OI_Repurposing"),
    ("Halofuginone", "halofuginone", "TGFb_Fibrosis_RAAS", "Fibrosis / Scleroderma", "Prolyl-tRNA synthetase / Smad3/ATF4 modulator; inhibits pathological fibrosis", 0.2, "Novel_OI_Hypothesis"),

    ("Panobinostat", "panobinostat", "Epigenetic_Chromatin", "Oncology / Myeloma", "Pan-HDAC inhibitor; chromatin remodeling & chaperone acetylation", 0.5, "CellGemma_Benchmark_Anchor"),
    ("Vorinostat", "vorinostat", "Epigenetic_Chromatin", "Cutaneous T-Cell Lymphoma", "Pan-HDAC inhibitor; upregulates osteogenic Runx2/BMP programs at low dose", 1.0, "Novel_OI_Repurposing"),
    ("Entinostat", "entinostat", "Epigenetic_Chromatin", "Oncology (Class I HDAC)", "Selective HDAC1/3 inhibitor; promotes osteoblast differentiation", 1.0, "Novel_OI_Repurposing"),
    ("JQ1", "(+)-JQ1", "Epigenetic_Chromatin", "Oncology / Fibrosis", "BET bromodomain inhibitor; suppresses MYC, TGF-beta/SMAD3 & IL6", 0.5, "Novel_OI_Hypothesis"),
    ("Decitabine", "decitabine", "Epigenetic_Chromatin", "Hematology (DNMTi)", "DNA methyltransferase inhibitor; demethylates silenced osteogenic promoters", 0.5, "Cross_Modal_DNMT1_Anchor"),

    ("CHIR-99021", "CHIR-99021", "Wnt_Bone_Anabolic", "Stem Cell / Regenerative Med", "Potent GSK3alpha/beta inhibitor; activates canonical Wnt/beta-catenin", 3.0, "Wnt_Osteogenic_Probe"),
    ("Tideglusib", "tideglusib", "Wnt_Bone_Anabolic", "Neurology / Dental Pulp Repair", "Clinical non-ATP-competitive GSK3beta inhibitor; dentin/bone repair", 2.0, "Novel_OI_Repurposing"),
    ("Simvastatin", "simvastatin", "Wnt_Bone_Anabolic", "Cardiology -> Bone Anabolic", "HMG-CoA reductase inhibitor; induces BMP-2 & osteoblast differentiation", 1.0, "Repurposing_Candidate"),
    ("Zoledronic acid", "zoledronic acid", "Wnt_Bone_Anabolic", "Bone / OI Standard of Care", "Nitrogen-containing bisphosphonate (FPPS inhibitor)", 5.0, "Clinical_OI_SOC_Control"),
    ("Alendronic acid", "alendronic acid", "Wnt_Bone_Anabolic", "Bone / Osteoporosis", "Oral aminobisphosphonate antiresorptive", 10.0, "Clinical_OI_Comparator"),
    ("Calcitriol", "calcitriol", "Wnt_Bone_Anabolic", "Endocrinology / Bone", "Active Vitamin D3 (VDR agonist); mineral homeostasis & osteoblast maturation", 0.1, "Bone_Physiology_Control"),
    ("Raloxifene", "raloxifene", "Wnt_Bone_Anabolic", "Osteoporosis (SERM)", "SERM; enhances bone collagen hydration/matrix quality & reduces resorption", 1.0, "Known_Preclinical_OI"),

    ("Dasatinib", "dasatinib", "Osteoimmunology_Senolytic", "CML -> Senolytics", "SRC/ABL/EPHA2 inhibitor; senolytic & osteoblast-promoting at low dose", 0.5, "CellGemma_Benchmark_Anchor"),
    ("Quercetin", "quercetin", "Osteoimmunology_Senolytic", "Nutraceutical / Senolytics", "Flavonoid senolytic (D+Q); antioxidant & anti-inflammatory", 10.0, "Senolytic_Candidate"),
    ("Fisetin", "fisetin", "Osteoimmunology_Senolytic", "Geroscience / Senolytics", "Potent flavonoid senolytic; clears senescent bone/stromal cells", 10.0, "Novel_OI_Repurposing"),
    ("Tofacitinib", "tofacitinib", "Osteoimmunology_Senolytic", "Rheumatoid Arthritis", "JAK1/3 inhibitor; blocks IL-6/IFN-gamma osteoimmune signaling", 1.0, "Novel_OI_Repurposing"),
    ("Baricitinib", "baricitinib", "Osteoimmunology_Senolytic", "Rheumatoid Arthritis", "JAK1/2 inhibitor; attenuates interferon & IL-6 bone inflammation", 1.0, "Novel_OI_Repurposing"),
    ("Dexamethasone", "dexamethasone", "Osteoimmunology_Senolytic", "Endocrinology / Inflammation", "Glucocorticoid; induces osteoblast apoptosis & bone loss", 1.0, "Negative_Catabolic_Control"),

    ("Metformin", "metformin", "Metabolism_Redox_Ferroptosis", "Diabetes -> Longevity/Bone", "AMPK activator / Complex I modulator; enhances osteogenesis", 50.0, "Repurposing_Candidate"),
    ("Bardoxolone methyl", "bardoxolone methyl", "Metabolism_Redox_Ferroptosis", "Nephrology / Nrf2", "Potent KEAP1-NRF2 activator; boosts glutathione & antioxidant defense", 0.1, "Novel_OI_Repurposing"),
    ("Acetylcysteine", "acetylcysteine", "Metabolism_Redox_Ferroptosis", "Toxicology / Redox", "NAC glutathione precursor; mitigates ER oxidative protein folding stress", 100.0, "Redox_Comparator"),
    ("Ferrostatin-1", "ferrostatin-1", "Metabolism_Redox_Ferroptosis", "Ferroptosis Biology", "Lipid peroxidation/ferroptosis inhibitor; protects GPX4-depleted cells", 2.0, "Novel_OI_Hypothesis"),
    ("Trametinib", "trametinib", "Metabolism_Redox_Ferroptosis", "Oncology (MEK1/2)", "MEK1/2 inhibitor; tests MAPK/ERK pathway observed in OI blood", 0.5, "CellGemma_Benchmark_Anchor"),
]


def resolve_one(query: str, tmp_json: Path) -> tuple[int | None, str | None]:
    if not tmp_json.exists():
        cmd = [UV_BIN, "run", str(PUBCHEM_SCRIPT), "resolve", "--name", query, "--output", str(tmp_json)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not tmp_json.exists():
            return None, None
    data = json.loads(tmp_json.read_text(encoding="utf-8"))
    if data.get("error"):
        return None, None
    ident = data.get("identifiers", {})
    cids = ident.get("IdentifierList", {}).get("CID", []) or ident.get("CID", [])
    props = data.get("properties", {}).get("PropertyTable", {}).get("Properties", [])
    if not cids or not props:
        return None, None
    p0 = props[0]
    smiles = p0.get("CanonicalSMILES") or p0.get("SMILES") or p0.get("ConnectivitySMILES") or p0.get("IsomericSMILES")
    return int(p0.get("CID", cids[0])), smiles


def main() -> None:
    tmp_dir = BASE_DIR / "data" / "_tmp_pubchem"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (name, query, cls, origin, mech, conc, status) in enumerate(COMPOUNDS):
        tmp_json = tmp_dir / f"c_{idx:02d}.json"
        cid, raw_smiles = resolve_one(query, tmp_json)
        if not raw_smiles:
            print(f"[WARN] Failed PubChem lookup for {name} ({query})")
            continue
        try:
            canon_smiles, rd_props = canonicalize_smiles(raw_smiles)
        except Exception as exc:
            print(f"[WARN] RDKit canonicalization failed for {name}: {exc}")
            continue
        rows.append({
            "drug_name": name,
            "pubchem_query": query,
            "pubchem_cid": cid,
            "canonical_smiles": canon_smiles,
            "concentration_um": conc,
            "cross_field_class": cls,
            "field_origin": origin,
            "mechanism": mech,
            "oi_prior_status": status,
            **rd_props,
        })
        print(f"  [{idx+1:02d}/{len(COMPOUNDS)}] {name:20s} CID={cid:<9d} MW={rd_props['mw']:6.1f} cLogP={rd_props['clogp']:5.2f} SMILES={canon_smiles[:45]}")

    out_df = pd.DataFrame(rows)
    out_path = BASE_DIR / "data" / "oi_drug_library.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {len(out_df)}/{len(COMPOUNDS)} verified compounds to {out_path}")


if __name__ == "__main__":
    main()
