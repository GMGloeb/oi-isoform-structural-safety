"""Study 4 Step 4.1B: Build verified HDAC isoform-selective, Pan-HDAC, Virtual SAR, and
Bone-Targeted Bisphosphonate-Conjugate library via PubChem + RDKit + cheminformatics-core alerts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED, Descriptors, FilterCatalog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cellgemma_oi_core import canonicalize_smiles

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
PUBCHEM_SCRIPT = Path("/Users/garrettgloeb/.gemini/config/plugins/chemistry/skills/pubchem_database/scripts/pubchem_api.py")
UV_BIN = os.path.expanduser("~/.local/bin/uv")


def compute_sa_score(mol: Chem.Mol) -> float:
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer
    return round(float(sascorer.calculateScore(mol)), 3)


def check_alerts(mol: Chem.Mol) -> str:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    cat = FilterCatalog.FilterCatalog(params)
    matches = [m.GetDescription() for m in cat.GetMatches(mol)]
    return "; ".join(sorted(set(matches))) if matches else "Clean"


PUBCHEM_PANEL = [
    # (name, pubchem_query, selectivity_class, warhead, conc_um, origin)
    ("Panobinostat", "panobinostat", "Pan-HDAC", "Hydroxamate", 0.5, "PubChem"),
    ("Vorinostat", "vorinostat", "Pan-HDAC", "Hydroxamate", 1.0, "PubChem"),
    ("Belinostat", "belinostat", "Pan-HDAC", "Hydroxamate", 0.5, "PubChem"),
    ("Givinostat", "givinostat", "Pan-HDAC", "Hydroxamate", 0.5, "PubChem"),
    ("Dacinostat", "dacinostat", "Pan-HDAC", "Hydroxamate", 0.5, "PubChem"),
    ("Tubastatin A", "tubastatin A", "HDAC6-Selective", "Hydroxamate", 1.0, "PubChem"),
    ("Ricolinostat", "ricolinostat", "HDAC6-Selective", "Hydroxamate", 1.0, "PubChem"),
    ("Citarinostat", "citarinostat", "HDAC6-Selective", "Hydroxamate", 1.0, "PubChem"),
    ("Nexturastat A", "nexturastat A", "HDAC6-Selective", "Hydroxamate", 1.0, "PubChem"),
    ("Entinostat", "entinostat", "ClassI-HDAC1/3", "Benzamide", 1.0, "PubChem"),
    ("Mocetinostat", "mocetinostat", "ClassI-HDAC1/2/3", "Benzamide", 1.0, "PubChem"),
    ("Tucidinostat", "tucidinostat", "ClassI-HDAC1/2/3/10", "Benzamide", 1.0, "PubChem"),
    ("Romidepsin", "romidepsin", "ClassI-HDAC1/2", "Cyclic_Depsipeptide", 0.05, "PubChem"),
    ("RGFP966", "RGFP966", "HDAC3-Selective", "Benzamide", 1.0, "PubChem"),
    ("PCI-34051", "PCI-34051", "HDAC8-Selective", "Hydroxamate", 1.0, "PubChem"),
]

CUSTOM_RDKIT = [
    ("Alendronate_PanoAcid_RDKit", "Cc1[nH]c2ccccc2c1CCNCCc1ccc(/C=C/C(=O)NCCCC(O)(P(=O)(O)O)P(=O)(O)O)cc1", "Bone-Targeted_HDACi", "Bisphosphonate_Amide", 0.5, "RDKit_Bone_Prodrug"),
    ("Alendronate_Tubastatin_RDKit", "Cn1c2ccccc2c2c1CN(Cc1ccc(C(=O)NCCCC(O)(P(=O)(O)O)P(=O)(O)O)cc1)CC2", "Bone-Targeted_HDAC6i", "Bisphosphonate_Amide", 1.0, "RDKit_Bone_Prodrug"),
]


def query_pubchem_smiles(query_name: str, out_json: Path) -> tuple[int, str]:
    if not out_json.exists():
        subprocess.run(
            [UV_BIN, "run", str(PUBCHEM_SCRIPT), "resolve", "--name", query_name, "--output", str(out_json)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    data = json.loads(out_json.read_text())
    props = data.get("properties", {}).get("PropertyTable", {}).get("Properties", [])
    if not props:
        raise ValueError(f"PubChem failed for {query_name}")
    rec = props[0]
    cid = int(rec["CID"])
    smi = rec.get("CanonicalSMILES") or rec.get("SMILES") or rec.get("ConnectivitySMILES") or rec.get("IsomericSMILES")
    if not smi:
        raise ValueError(f"No SMILES in PubChem response for {query_name}: {list(rec.keys())}")
    return cid, smi


def main() -> None:
    tmp_dir = DATA_DIR / "_tmp_pubchem_s4"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, qname, sclass, warhead, conc, origin in PUBCHEM_PANEL:
        slug = name.lower().replace(" ", "_").replace("-", "_")
        cid, raw_smi = query_pubchem_smiles(qname, tmp_dir / f"{slug}.json")
        canon, props = canonicalize_smiles(raw_smi)
        mol = Chem.MolFromSmiles(canon)
        rows.append({
            "compound_name": name,
            "selectivity_class": sclass,
            "warhead": warhead,
            "concentration_um": conc,
            "source_origin": f"CID:{cid}",
            "canonical_smiles": canon,
            "sa_score": compute_sa_score(mol),
            "qed": round(float(QED.qed(mol)), 3),
            "structural_alerts": check_alerts(mol),
            **props,
        })

    # Add Study 2 Virtual SAR Leads + negative control directly from data/study2_analog_library.csv
    s2 = pd.read_csv(DATA_DIR / "study2_analog_library.csv").set_index("analog_name")
    s2_picks = [
        ("Pano_Meta_CHEMBL4117802", "Study2_Lead_Meta", "Hydroxamate"),
        ("Pano_Acid_CHEMBL3527526", "Study2_Lead_NonHydroxamate", "Carboxylic_Acid"),
        ("Pano_5F_Indole_RDKit", "Study2_Lead_Fluoro", "Hydroxamate"),
        ("Pano_DesMe_Indole_RDKit", "Study2_NegControl", "Hydroxamate"),
        ("CBZ_Hydroxamate_RDKit", "Study2_Chimera_Lead", "Hydroxamate"),
    ]
    for nm, sclass, wh in s2_picks:
        r = s2.loc[nm]
        canon, props = canonicalize_smiles(str(r["canonical_smiles"]))
        mol = Chem.MolFromSmiles(canon)
        rows.append({
            "compound_name": nm,
            "selectivity_class": sclass,
            "warhead": wh,
            "concentration_um": float(r["concentration_um"]),
            "source_origin": str(r["source_origin"]),
            "canonical_smiles": canon,
            "sa_score": compute_sa_score(mol),
            "qed": round(float(QED.qed(mol)), 3),
            "structural_alerts": check_alerts(mol),
            **props,
        })

    # Add Bone-Targeted Bisphosphonate Prodrugs
    for nm, smi, sclass, wh, conc, origin in CUSTOM_RDKIT:
        canon, props = canonicalize_smiles(smi)
        mol = Chem.MolFromSmiles(canon)
        rows.append({
            "compound_name": nm,
            "selectivity_class": sclass,
            "warhead": wh,
            "concentration_um": conc,
            "source_origin": origin,
            "canonical_smiles": canon,
            "sa_score": compute_sa_score(mol),
            "qed": round(float(QED.qed(mol)), 3),
            "structural_alerts": check_alerts(mol),
            **props,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "study4_hdac_library.csv", index=False)
    print(f"Saved {len(df)} Study 4 compounds -> data/study4_hdac_library.csv")
    print(df[["compound_name", "selectivity_class", "warhead", "mw", "clogp", "tpsa", "sa_score", "qed", "structural_alerts"]].to_string(index=False))


if __name__ == "__main__":
    main()
