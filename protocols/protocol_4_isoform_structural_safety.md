# Protocol 4: HDAC Isoform Deconvolution, 3D Structural Binding Physics, Cross-Genotype Generalization, and Safety Triage in Osteogenesis Imperfecta

**Project Root:** `/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies`  
**Author / Investigator:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Foundation Model:** `google/cellgemma-e4b` (Apache 2.0, Gemma 4 E4B backbone)

---

## 1. Scientific Rationale & Capstone Objective

Studies 1–3 converged independently from three computational angles on **panobinostat** as the top pharmacological rescuer of the human *COL1A1* p.G425S OI state. However, translating pan-HDAC hydroxamates into a chronic/pediatric skeletal disorder faces two fundamental barriers left unresolved by 1D SMILES transcriptomics alone:
1. **The Isoform Paradox:** In Study 3, single-gene `HDAC1` knockdown failed to reproduce panobinostat's OI rescue (`S_Mod = -0.06378`), implicating either cytosolic **HDAC6** (microtubule/HSP90 chaperone remodeling), **HDAC2/HDAC3** redundancy, or multi-isoform coordination. If an **HDAC6-selective** inhibitor or non-hydroxamate carboxylic acid (`Pano_Acid_CHEMBL3527526`) captures panobinostat's *GBF1*/*IGFBP5* rescue, systemic toxicity drops dramatically.
2. **Physical Receptor Geometry & Safety Margin:** `CellGemma` inferred Study 2's SAR directly from 1D canonical SMILES without 3D active-site coordinates, and tested only `COL1A1` p.G425S fibroblasts and whole blood.

**Protocol 4** unifies `CellGemma` perturbation genomics, **3D AutoDock Vina molecular docking + MMFF94s conformational strain** against experimental human **HDAC1 (`12GR`)** and **HDAC6 catalytic domain 2 (`5EDU`)** crystal structures, **pan-genotype GEO OI validation** (*FKBP10* recessive OI Type XI `GSE180838`, *IFITM5* OI Type V `GSE268601`, severe dominant *Col1a1* `GSE220601`), and **multi-tissue safety profiling** (`hepg2` hepatocyte + `parse` immune/PBMC + RDKit PAINS/Brenk/ADMET filters).

---

## 2. Environment & Prerequisites

- `.venv` (`torch` MPS `bfloat16` `attn_implementation="eager"`, `rdkit`, `scipy`, `pandas`, `openpyxl`, `matplotlib`, `seaborn`) and `scripts/cellgemma_oi_core.py`.
- `uv` + `cheminformatics-physics`, `cheminformatics-core`, `pdb-database` skill pipelines, and `AutoDock Vina v1.2.7` (`~/.local/bin/vina`, Apache 2.0).
- `.licenses/` notification records created for RCSB PDB, AutoDock Vina, Open Babel, OpenMM/PDBFixer, RDKit, PubChem, and ChEMBL.

---

## 3. Step-by-Step Execution Pipeline

### Step 4.1 — Isoform-Resolved HDAC Library & Cross-Genotype GEO Preparation
1. Query PubChem/RDKit (`scripts/study4_build_libraries.py`) to assemble **20 verified compounds**:
   - **Pan-HDAC Benchmarks & Leads:** `Panobinostat`, `Vorinostat`, `Belinostat`, `Givinostat`, `Dacinostat`, `Pano_Meta_CHEMBL4117802`, `Pano_Acid_CHEMBL3527526`, `Pano_DesMe_Indole_RDKit` (negative control), `CBZ_Hydroxamate_RDKit`.
   - **HDAC6-Selective Class IIb:** `Tubastatin A`, `Ricolinostat`, `Citarinostat`, `Nexturastat A`.
   - **Class I / Isoform-Selective:** `Entinostat` (HDAC1/3), `Romidepsin` (HDAC1/2), `Mocetinostat` (HDAC1/2/3), `Tucidinostat` (HDAC1/2/3/10), `RGFP966` (HDAC3), `PCI-34051` (HDAC8).
   - **Bone-Targeted Conjugates (RDKit Design):** `Alendronate-PanoAcid` and `Alendronate-TubastatinA` bisphosphonate-tethered prodrug chimeras (`SA Score`, MW, cLogP, TPSA, QED, PAINS/Brenk structural alerts via `cheminformatics-core`).
2. Download and preprocess **3 additional OI GEO cohorts** (`scripts/study4_prepare_genotypes.py`):
   - `GSE180838` (Human *FKBP10*-mutant recessive OI Type XI)
   - `GSE268601` (Murine *Ifitm5* p.S40L OI Type V, ortholog-mapped to human HGNC symbols)
   - `GSE220601` (Murine severe dominant *Col1a1* OI bone, ortholog-mapped to human HGNC symbols)

### Step 4.2 — Local `CellGemma` Isoform Deconvolution, Genotype Transfer & Safety Triage
1. **Genetic Isoform Deconvolution (`rpe1` decoder on `425S`):** All 11 zinc HDACs (`HDAC1`–`HDAC11`), `SIRT1`, `HSP90AA1`, `HSP90AB1`, plus combinatorial pairs (`HDAC1+HDAC6`, `HDAC2+HDAC6`, `HDAC3+HDAC6`, `HDAC6+HSP90AB1`), and replicate-paired (`4 WT vs 4 425S`) runs for `HDAC2`, `HDAC3`, `HDAC6`, `HDAC8`.
2. **Small-Molecule Isoform Screen (`tahoe` decoder on `425S`):** All HDAC6/Class I/pan-HDAC/bone-targeted drugs, plus **replicate validation (`n=4 WT vs n=4 425S`)** for top selective hits (`Tubastatin A`, `Ricolinostat`, `Citarinostat`, `Pano_Acid_CHEMBL3527526`, `Alendronate_PanoAcid`).
3. **Human *FKBP10* Genotype Transfer (`GSE180838` baseline, `tahoe` decoder):** Direct conditioning of `Panobinostat`, `Pano_Acid_CHEMBL3527526`, top `HDAC6i`, `ISRIB`, `CBZ_Hydroxamate_RDKit`, and `Alendronate_PanoAcid` onto primary human *FKBP10*-deficient patient cells.
4. **Cross-Organ Safety Triage (`hepg2` hepatocyte `target_sum=10000` & `parse` immune `target_sum=50000`):** Quantify stress, apoptosis/TP53/CDKN1A activation, and hepatotoxicity transcriptional footprints across lead compounds vs. safe controls.

### Step 4.3 — 3D Receptor Preparation, Vina Docking (`HDAC1` `12GR` vs `HDAC6` `5EDU`), and Conformational Strain
1. Protonate all Study 4 HDACi + Study 2 SAR analogs at `pH 7.4` using `protonate_ligands.py` (Open Babel `OBPhModel::CorrectForPH` + ETKDGv3 3D embedding).
2. Protonate **human HDAC1 (`12GR`, `2.30 Å`)** and **human HDAC6 CD2 (`5EDU`, `2.79 Å`)** using `protonate_receptor.py` (`OpenMM + PDBFixer`, `pH 7.4`, keeping catalytic `ZN` cofactor and anchoring box center on co-crystallized `A1DB1` / `TSN`).
3. Dock **100% of the series** with `molecular_docking_vina.py` (AutoDock Vina v1.2.7 + Meeko, computing $\Delta G_{\mathrm{dock}}$, bound $\Delta E_{\mathrm{strain}}$, active-site zinc-chelation distance $d_{\mathrm{Zn}}$, and isoform selectivity $\Delta\Delta G_{\mathrm{HDAC6}-\mathrm{HDAC1}}$), correlating 3D docking physics against `CellGemma` $Z_{\mathrm{steer}}$.

### Step 4.4 — Cross-Cohort Triangulation, Publication Figures & Manuscript Packaging
- Score all leads across **all 5 OI cohorts** (`GSE163812`, `GSE160207`, `GSE180838`, `GSE268601`, `GSE220601`).
- Generate 4 publication figures (`s4_fig1`–`s4_fig4`), compile `manuscript/study4_oi_isoform_structural_safety.tex` $\rightarrow$ `.pdf` (Author: Garrett M. Gloeb, University of Nebraska Medical Center), and package standalone `study4_oi_isoform_structural_safety_github.zip` to Downloads.
