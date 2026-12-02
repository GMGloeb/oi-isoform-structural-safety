"""Study 4 Step 4.3/4.4 Post-Analysis:
1. Cross-genotype CMap connectivity scoring across 5 independent OI cohorts:
   GSE163812 (COL1A1 G425S fibro), GSE160207 (COL1A1 blood),
   GSE180838 (Human FKBP10/COL1A2/COL1A1 bone), GSE268601 (IFITM5 Type V bone),
   and GSE220601 (Col1a1Jrt/+ severe dominant bone).
2. 3D AutoDock Vina + MMFF94s strain + catalytic Zn2+ coordination analysis
   on HDAC1 (12GR) and HDAC6 CD2 (5EDU).
3. Unified Efficacy x Cross-Genotype x 3D Physics x K562/Blood Safety Scorecard.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy import stats

from cache_utils import load_cache_npz

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
GEO_DIR = DATA_DIR / "geo_oi"
S4_GEO = DATA_DIR / "geo_oi_s4"
RES_DIR = BASE / "results"
S4_CACHE = RES_DIR / "study4_lfc_cache"


def load_cohort_sigs() -> dict[str, tuple[set[str], set[str]]]:
    sigs: dict[str, tuple[set[str], set[str]]] = {}

    de163 = pd.read_csv(GEO_DIR / "GSE163812_de_summary.csv")
    d = de163[de163["pval_oi_vs_wt"] < 0.05]
    sigs["GSE163812_COL1A1_G425S"] = (
        set(d.sort_values("log2fc_oi_vs_wt", ascending=False).head(150)["gene"]),
        set(d.sort_values("log2fc_oi_vs_wt", ascending=True).head(150)["gene"]),
    )

    de160 = pd.read_csv(GEO_DIR / "GSE160207_de_summary.csv")
    d = de160[de160["pval_oi_blood"] < 0.05]
    sigs["GSE160207_COL1A1_Blood"] = (
        set(d.sort_values("log2fc_oi_blood_vs_ctrl", ascending=False).head(150)["gene"]),
        set(d.sort_values("log2fc_oi_blood_vs_ctrl", ascending=True).head(150)["gene"]),
    )

    de180 = pd.read_csv(S4_GEO / "GSE180838_de_summary.csv")
    d = de180[de180["pval_all_oi_vs_ctrl"] < 0.05]
    sigs["GSE180838_FKBP10_Bone"] = (
        set(de180.sort_values("log2fc_fkbp10_vs_ctrl", ascending=False).head(150)["gene"]),
        set(de180.sort_values("log2fc_fkbp10_vs_ctrl", ascending=True).head(150)["gene"]),
    )
    sigs["GSE180838_AllOI_Bone"] = (
        set(d.sort_values("log2fc_all_oi_vs_ctrl", ascending=False).head(150)["gene"]),
        set(d.sort_values("log2fc_all_oi_vs_ctrl", ascending=True).head(150)["gene"]),
    )

    de268 = pd.read_csv(S4_GEO / "GSE268601_de_summary.csv")
    d = de268[de268["pval_ifitm5"] < 0.05]
    sigs["GSE268601_IFITM5_TypeV"] = (
        set(d.sort_values("log2fc_ifitm5_vs_wt", ascending=False).head(150)["gene"]),
        set(d.sort_values("log2fc_ifitm5_vs_wt", ascending=True).head(150)["gene"]),
    )

    de220 = pd.read_csv(S4_GEO / "GSE220601_de_summary.csv")
    d = de220[de220["pval_col1a1jrt"] < 0.05]
    sigs["GSE220601_Col1a1Jrt_Bone"] = (
        set(d.sort_values("log2fc_col1a1jrt_vs_wt", ascending=False).head(150)["gene"]),
        set(d.sort_values("log2fc_col1a1jrt_vs_wt", ascending=True).head(150)["gene"]),
    )
    return sigs


def cmap_score_perm(vec: np.ndarray, g2i: dict[str, int], up_g: set[str], dn_g: set[str], n_perm: int = 1000, seed: int = 42) -> tuple[float, float]:
    up_idx = [g2i[g] for g in up_g if g in g2i]
    dn_idx = [g2i[g] for g in dn_g if g in g2i]
    if not up_idx or not dn_idx:
        return 0.0, 1.0
    # Disease inversion: drug should push OI-UP genes DOWN and OI-DN genes UP -> positive score means rescue!
    obs = float(vec[dn_idx].mean() - vec[up_idx].mean())
    rng = np.random.default_rng(seed)
    n_g = len(vec)
    nu, nd = len(up_idx), len(dn_idx)
    hits = 0
    for _ in range(n_perm):
        perm = rng.choice(n_g, size=nu + nd, replace=False)
        s = float(vec[perm[:nd]].mean() - vec[perm[nd:]].mean())
        if s >= obs:
            hits += 1
    p_val = (hits + 1.0) / (n_perm + 1.0)
    return obs, p_val


def parse_zn_coords(pdb_path: Path, pocket_center: list[float]) -> np.ndarray | None:
    zns = []
    for line in pdb_path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and "ZN" in line[12:20].upper():
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            zns.append(np.array([x, y, z]))
    if not zns:
        return None
    pc = np.array(pocket_center)
    return min(zns, key=lambda v: float(np.linalg.norm(v - pc)))


def compute_min_zn_distance(sdf_path: Path, zn_xyz: np.ndarray | None) -> dict[str, float]:
    if zn_xyz is None or not sdf_path.exists():
        return {}
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    dists: dict[str, list[float]] = {}
    for m in suppl:
        if m is None or m.GetNumConformers() == 0:
            continue
        cid = m.GetProp("compound_id") if m.HasProp("compound_id") else (m.GetProp("_Name") if m.HasProp("_Name") else "")
        conf = m.GetConformer()
        # Focus on O/N/S/P coordinating heteroatoms
        min_d = 999.0
        for a in m.GetAtoms():
            if a.GetAtomicNum() in (7, 8, 15, 16):
                pos = np.array(conf.GetAtomPosition(a.GetIdx()))
                d = float(np.linalg.norm(pos - zn_xyz))
                if d < min_d:
                    min_d = d
        dists.setdefault(cid, []).append(min_d)
    return {k: round(min(v), 3) for k, v in dists.items()}


def main() -> None:
    all_runs = pd.read_csv(RES_DIR / "study4_all_runs.csv")
    lib = pd.read_csv(DATA_DIR / "study4_hdac_library.csv")

    # 1. Cross-Genotype CMap Inversion Matrix for all 22 drugs on 425S (mean-centered across the 22 drugs)
    drugs425 = all_runs[all_runs["kind"] == "drug_425s"].copy()
    vecs = {}
    genes = None
    for _, r in drugs425.iterrows():
        arr = load_cache_npz(S4_CACHE / f"{r['run_id']}.npz")
        genes = arr["genes"].tolist()
        vecs[r["pert_name"]] = arr["residual_vec"].astype(np.float64)
    g2i = {g: i for i, g in enumerate(genes)}
    mat = np.vstack(list(vecs.values()))
    cent_mean = mat.mean(axis=0)

    sigs = load_cohort_sigs()
    cmap_rows = []
    for nm, v in vecs.items():
        vc = v - cent_mean
        row = {"compound_name": nm}
        inv_scores = []
        for cname, (up_g, dn_g) in sigs.items():
            sc, pv = cmap_score_perm(vc, g2i, up_g, dn_g, n_perm=1000, seed=42)
            row[f"inv_{cname}"] = round(sc, 5)
            row[f"p_{cname}"] = round(pv, 4)
            inv_scores.append(sc)
        row["mean_5cohort_inversion"] = round(float(np.mean(inv_scores)), 5)
        cmap_rows.append(row)
    cmap_df = pd.DataFrame(cmap_rows)
    cmap_df.to_csv(RES_DIR / "study4_cross_genotype_cmap.csv", index=False)

    # 2. Docking Summary Integration (HDAC1 12GR vs HDAC6 5EDU)
    d1_path = RES_DIR / "docking_hdac1" / "docking_physics_summary.csv"
    d6_path = RES_DIR / "docking_hdac6" / "docking_physics_summary.csv"
    dock_df = pd.DataFrame()
    if d1_path.exists() and d6_path.exists():
        d1 = pd.read_csv(d1_path)
        d6 = pd.read_csv(d6_path)
        zn1 = parse_zn_coords(DATA_DIR / "docking" / "receptors" / "hdac1_12GR_ph74.pdb", [-10.502, 50.903, 19.256])
        zn6 = parse_zn_coords(DATA_DIR / "docking" / "receptors" / "hdac6_5EDU_ph74.pdb", [-1.424, 8.13, 5.906])
        dzn1 = compute_min_zn_distance(RES_DIR / "docking_hdac1" / "all_docked_poses.sdf", zn1)
        dzn6 = compute_min_zn_distance(RES_DIR / "docking_hdac6" / "all_docked_poses.sdf", zn6)

        d1 = d1.rename(columns={
            "compound_id": "compound_name",
            "docking_score_kcal_mol": "hdac1_vina_kcal",
            "strain_energy_kcal_mol": "hdac1_strain_kcal",
        })[["compound_name", "hdac1_vina_kcal", "hdac1_strain_kcal"]]
        d6 = d6.rename(columns={
            "compound_id": "compound_name",
            "docking_score_kcal_mol": "hdac6_vina_kcal",
            "strain_energy_kcal_mol": "hdac6_strain_kcal",
        })[["compound_name", "hdac6_vina_kcal", "hdac6_strain_kcal"]]
        dock_df = pd.merge(d1, d6, on="compound_name", how="outer")
        dock_df["ddG_hdac6_minus_hdac1"] = (dock_df["hdac6_vina_kcal"] - dock_df["hdac1_vina_kcal"]).round(3)
        dock_df["hdac1_min_dZn_A"] = dock_df["compound_name"].map(dzn1)
        dock_df["hdac6_min_dZn_A"] = dock_df["compound_name"].map(dzn6)
        dock_df.to_csv(RES_DIR / "study4_docking_hdac1_vs_hdac6.csv", index=False)

    # 3. Unified Translational Scorecard
    score_df = drugs425.rename(columns={"pert_name": "compound_name"})[
        ["compound_name", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]
    ].merge(
        lib[["compound_name", "selectivity_class", "warhead", "mw", "clogp", "tpsa", "sa_score", "qed", "structural_alerts"]],
        on="compound_name", how="left",
    ).merge(cmap_df[["compound_name", "mean_5cohort_inversion", "inv_GSE180838_FKBP10_Bone", "inv_GSE268601_IFITM5_TypeV", "inv_GSE220601_Col1a1Jrt_Bone"]], on="compound_name", how="left")

    if len(dock_df) > 0:
        score_df = score_df.merge(dock_df, on="compound_name", how="left")

    # Attach FKBP10 direct patient scores & K562/Blood safety burden
    fkbp = all_runs[all_runs["kind"] == "human_fkbp10_bone"][["pert_name", "raw_steer_score"]].rename(
        columns={"pert_name": "compound_name", "raw_steer_score": "fkbp10_direct_steer"}
    )
    sk562 = all_runs[all_runs["kind"] == "safety_k562"][["pert_name", "safety_stress_pos_mean"]].rename(
        columns={"pert_name": "compound_name", "safety_stress_pos_mean": "k562_stress_burden"}
    )
    sbld = all_runs[all_runs["kind"] == "safety_blood"][["pert_name", "safety_stress_pos_mean"]].rename(
        columns={"pert_name": "compound_name", "safety_stress_pos_mean": "blood_stress_burden"}
    )
    score_df = score_df.merge(fkbp, on="compound_name", how="left").merge(sk562, on="compound_name", how="left").merge(sbld, on="compound_name", how="left")
    score_df = score_df.sort_values("raw_steer_score", ascending=False)
    score_df.to_csv(RES_DIR / "study4_translational_scorecard.csv", index=False)

    print("\n=== Study 4 Unified Translational Scorecard ===")
    cols = ["compound_name", "selectivity_class", "raw_steer_score", "mean_5cohort_inversion", "hdac6_vina_kcal", "hdac1_vina_kcal", "ddG_hdac6_minus_hdac1", "k562_stress_burden", "qed"]
    cols = [c for c in cols if c in score_df.columns]
    print(score_df[cols].to_string(index=False))

    if len(dock_df) > 0:
        valid = score_df.dropna(subset=["hdac6_vina_kcal", "raw_steer_score"])
        if len(valid) >= 5:
            r6, p6 = stats.spearmanr(-valid["hdac6_vina_kcal"], valid["raw_steer_score"])
            r1, p1 = stats.spearmanr(-valid["hdac1_vina_kcal"], valid["raw_steer_score"])
            print(f"\nDocking vs CellGemma Steering Correlations (n={len(valid)}): HDAC6 rho={r6:.3f} (p={p6:.4f}) | HDAC1 rho={r1:.3f} (p={p1:.4f})")


if __name__ == "__main__":
    main()
