"""Study 4 Step 4.2: HDAC Isoform Deconvolution, Cross-Genotype Transfer (FKBP10 & COL1A2),
and Multi-Organ Safety Triage (K562 Hematopoietic & Healthy Donor Whole Blood) via CellGemma.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cache_utils import load_cache_npz
from cellgemma_oi_core import (
    CellGemmaLocalRunner,
    format_combo_perturbation,
    format_crispr_perturbation,
    format_drug_perturbation,
)

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
GEO_DIR = DATA_DIR / "geo_oi"
S4_GEO = DATA_DIR / "geo_oi_s4"
RES_DIR = BASE / "results"
S4_CACHE = RES_DIR / "study4_lfc_cache"
S4_CKPT = RES_DIR / "study4_predictions.jsonl"

TARGET_SUMS = {
    "tahoe": 2200.0,
    "rpe1": 12800.0,
    "parse": 50000.0,
}

HDAC_FAMILY = [
    "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6",
    "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "SIRT1", "HSP90AA1", "HSP90AB1",
]
HDAC_COMBOS = [
    ("HDAC1", "HDAC6"),
    ("HDAC2", "HDAC6"),
    ("HDAC3", "HDAC6"),
    ("HDAC6", "HSP90AB1"),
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

SAFETY_STRESS_GENES = [
    "CDKN1A", "TP53", "BTG2", "GADD45A", "BBC3", "PMAIP1", "FAS", "BAX",
    "DDIT3", "ATF4", "ATF3", "TRIB3", "HMOX1", "NQO1", "TNF", "IL1B", "IL6", "CXCL8",
]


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


def compute_safety_burden(vec: np.ndarray, g2i: dict[str, int]) -> dict[str, float]:
    idxs = [g2i[g] for g in SAFETY_STRESS_GENES if g in g2i]
    vals = vec[idxs] if idxs else np.array([0.0])
    pos_stress = float(np.maximum(vals, 0.0).mean())
    total_abs = float(np.abs(vec).mean())
    n_active = int(np.sum(np.abs(vec) > 1e-6))
    return {
        "safety_stress_pos_mean": round(pos_stress, 5),
        "safety_mean_abs_shift": round(total_abs, 5),
        "safety_n_active": n_active,
    }


def load_done() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if S4_CKPT.exists():
        with open(S4_CKPT, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    rec = json.loads(l)
                    done[rec["run_id"]] = rec
    return done


def load_gse163812_baselines() -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    df = pd.read_csv(GEO_DIR / "GSE163812_baseline_profiles.csv")
    wt_mean = dict(zip(df["gene"], df["wt_fibroblast_raw_mean"]))
    oi_mean = dict(zip(df["gene"], df["oi_425s_fibroblast_raw_mean"]))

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
    reps = {}
    for src, ttl in zip(sources, titles):
        if "WT+GFP" in ttl:
            reps[f"WT_rep{ttl.split('rep')[-1]}"] = grouped[src].to_dict()
        elif "425S+GFP" in ttl:
            reps[f"425S_rep{ttl.split('rep')[-1]}"] = grouped[src].to_dict()
    return wt_mean, oi_mean, reps


def run_one(
    runner: CellGemmaLocalRunner,
    done: dict[str, dict[str, Any]],
    run_id: str,
    stage: str,
    kind: str,
    pert_name: str,
    context_id: str,
    dataset: str,
    expr_map: dict[str, float] | None,
    pert_text: str,
    builtin_idx: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    if run_id in done and (S4_CACHE / f"{run_id}.npz").exists():
        print(f"  [SKIP] {run_id}")
        return

    if builtin_idx is not None:
        genes, ctrl, base, cid = runner.get_builtin_control(dataset, builtin_idx)
    else:
        assert expr_map is not None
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
        S4_CACHE / f"{run_id}.npz",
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
        "dataset": dataset,
        "gen_meta": res["gen_meta"],
        "n_up": len(res["up_genes"]),
        "n_down": len(res["down_genes"]),
        "up_genes": res["up_genes"],
        "down_genes": res["down_genes"],
    }
    if extra:
        rec.update(extra)
    with open(S4_CKPT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    done[run_id] = rec
    gm = res["gen_meta"]
    print(
        f"  [DONE] {run_id:45s} | {gm['elapsed_s']:5.1f}s ({gm['tok_per_s']:.1f} tok/s) | "
        f"+{len(res['up_genes']):2d}/-{len(res['down_genes']):2d} | top+={res['up_genes'][:4]} top-={res['down_genes'][:4]}"
    )


def run_isoforms_genetic(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 4 STAGE 4.1A: Genetic HDAC Isoform Deconvolution ===")
    _, oi_mean, reps = load_gse163812_baselines()

    for g in HDAC_FAMILY:
        run_one(
            runner, done,
            run_id=f"S4_isoKD_{g}_425s",
            stage="S4_Iso_Genetic",
            kind="single_kd_425s",
            pert_name=g,
            context_id="425S_mean",
            dataset="rpe1",
            expr_map=oi_mean,
            pert_text=format_crispr_perturbation(g, runner.kg),
        )
    for a, b in HDAC_COMBOS:
        pert = format_combo_perturbation([format_crispr_perturbation(a, runner.kg), format_crispr_perturbation(b, runner.kg)])
        run_one(
            runner, done,
            run_id=f"S4_isoCombo_{a}_{b}_425s",
            stage="S4_Iso_Genetic",
            kind="combo_kd_425s",
            pert_name=f"{a}+{b}",
            context_id="425S_mean",
            dataset="rpe1",
            expr_map=oi_mean,
            pert_text=pert,
        )
    hd6_pert = format_crispr_perturbation("HDAC6", runner.kg)
    for rep_id in ["WT_rep1", "WT_rep2", "WT_rep3", "WT_rep4", "425S_rep1", "425S_rep2", "425S_rep3", "425S_rep4"]:
        run_one(
            runner, done,
            run_id=f"S4_repKD_HDAC6_{rep_id}",
            stage="S4_Iso_Genetic",
            kind="hdac6_replicate",
            pert_name="HDAC6",
            context_id=rep_id,
            dataset="rpe1",
            expr_map=reps[rep_id],
            pert_text=hd6_pert,
        )


def run_isoforms_drugs(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 4 STAGE 4.1B: 22-Compound HDAC Isoform & Bone-Targeted Screen ===")
    wt_mean, oi_mean, reps = load_gse163812_baselines()
    lib = pd.read_csv(DATA_DIR / "study4_hdac_library.csv")

    for _, row in lib.iterrows():
        nm = str(row["compound_name"])
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(row["canonical_smiles"]), float(row["concentration_um"]))
        run_one(
            runner, done,
            run_id=f"S4_drug425s_{slug}",
            stage="S4_Iso_Drugs",
            kind="drug_425s",
            pert_name=nm,
            context_id="425S_mean",
            dataset="tahoe",
            expr_map=oi_mean,
            pert_text=pert,
            extra={"selectivity_class": str(row["selectivity_class"]), "warhead": str(row["warhead"])},
        )

    # Paired replicate validation for Tubastatin A (HDAC6-Selective) and Pano_Acid (Non-Hydroxamate)
    lib_idx = lib.set_index("compound_name")
    for nm in ["Tubastatin A", "Pano_Acid_CHEMBL3527526"]:
        r = lib_idx.loc[nm]
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(r["canonical_smiles"]), float(r["concentration_um"]))
        for rep_id in ["WT_rep1", "WT_rep2", "WT_rep3", "WT_rep4", "425S_rep1", "425S_rep2", "425S_rep3", "425S_rep4"]:
            run_one(
                runner, done,
                run_id=f"S4_repDrug_{slug}_{rep_id}",
                stage="S4_Iso_Drugs",
                kind="drug_replicate",
                pert_name=nm,
                context_id=rep_id,
                dataset="tahoe",
                expr_map=reps[rep_id],
                pert_text=pert,
                extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
            )

    # WT_mean controls for Ricolinostat, Citarinostat, Alendronate prodrugs
    for nm in ["Ricolinostat", "Citarinostat", "Alendronate_PanoAcid_RDKit", "Alendronate_Tubastatin_RDKit"]:
        r = lib_idx.loc[nm]
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(r["canonical_smiles"]), float(r["concentration_um"]))
        run_one(
            runner, done,
            run_id=f"S4_drugWT_{slug}",
            stage="S4_Iso_Drugs",
            kind="drug_wt_mean",
            pert_name=nm,
            context_id="WT_mean",
            dataset="tahoe",
            expr_map=wt_mean,
            pert_text=pert,
            extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
        )


def run_genotypes_and_safety(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 4 STAGE 4.3/4.4: Human FKBP10/COL1A2 Transfer & K562/Blood Safety ===")
    gse180 = pd.read_csv(S4_GEO / "GSE180838_baseline_profiles.csv")
    fkbp_map = dict(zip(gse180["gene"], gse180["oi_fkbp10_mean"]))
    col1a2_map = dict(zip(gse180["gene"], gse180["oi_col1a2_b8"]))
    blood_df = pd.read_csv(GEO_DIR / "GSE160207_baseline_profiles.csv")
    blood_ctrl_map = dict(zip(blood_df["gene"], blood_df["ctrl_blood_raw_mean"]))

    lib = pd.read_csv(DATA_DIR / "study4_hdac_library.csv").set_index("compound_name")

    fkbp_drugs = ["Panobinostat", "Pano_Acid_CHEMBL3527526", "Pano_Meta_CHEMBL4117802", "Tubastatin A", "Ricolinostat", "Alendronate_PanoAcid_RDKit"]
    for nm in fkbp_drugs:
        r = lib.loc[nm]
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(r["canonical_smiles"]), float(r["concentration_um"]))
        run_one(
            runner, done,
            run_id=f"S4_fkbp10_{slug}",
            stage="S4_Genotypes",
            kind="human_fkbp10_bone",
            pert_name=nm,
            context_id="GSE180838_FKBP10",
            dataset="tahoe",
            expr_map=fkbp_map,
            pert_text=pert,
            extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
        )

    for nm in ["Panobinostat", "Pano_Acid_CHEMBL3527526", "Tubastatin A"]:
        r = lib.loc[nm]
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(r["canonical_smiles"]), float(r["concentration_um"]))
        run_one(
            runner, done,
            run_id=f"S4_col1a2_{slug}",
            stage="S4_Genotypes",
            kind="human_col1a2_bone",
            pert_name=nm,
            context_id="GSE180838_COL1A2",
            dataset="tahoe",
            expr_map=col1a2_map,
            pert_text=pert,
            extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
        )

    safety_drugs = ["Panobinostat", "Vorinostat", "Pano_Acid_CHEMBL3527526", "Pano_Meta_CHEMBL4117802", "Tubastatin A", "Alendronate_PanoAcid_RDKit"]
    for nm in safety_drugs:
        r = lib.loc[nm]
        slug = nm.replace(" ", "_").replace("-", "")
        pert = format_drug_perturbation(nm, str(r["canonical_smiles"]), float(r["concentration_um"]))
        # K562 myeloid/hematopoietic cytopenia baseline
        run_one(
            runner, done,
            run_id=f"S4_safetyK562_{slug}",
            stage="S4_Safety",
            kind="safety_k562",
            pert_name=nm,
            context_id="K562_builtin_0",
            dataset="k562",
            expr_map=None,
            pert_text=pert,
            builtin_idx=0,
            extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
        )
        # Healthy whole blood PBMC baseline
        run_one(
            runner, done,
            run_id=f"S4_safetyBlood_{slug}",
            stage="S4_Safety",
            kind="safety_blood",
            pert_name=nm,
            context_id="GSE160207_Ctrl",
            dataset="parse",
            expr_map=blood_ctrl_map,
            pert_text=pert,
            extra={"selectivity_class": str(r["selectivity_class"]), "warhead": str(r["warhead"])},
        )


def analyze() -> None:
    if not S4_CKPT.exists():
        raise FileNotFoundError(S4_CKPT)
    recs, seen = [], set()
    with open(S4_CKPT, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                if r["run_id"] not in seen:
                    seen.add(r["run_id"])
                    recs.append(r)

    rows = []
    for r in recs:
        arr = load_cache_npz(S4_CACHE / f"{r['run_id']}.npz")
        genes = arr["genes"].tolist()
        res_vec = arr["residual_vec"].astype(np.float64)
        g2i = {g: i for i, g in enumerate(genes)}
        m = compute_steer(res_vec, g2i)
        sb = compute_safety_burden(res_vec, g2i)
        rows.append({
            "run_id": r["run_id"],
            "stage": r["stage"],
            "kind": r["kind"],
            "pert_name": r["pert_name"],
            "context_id": r["context_id"],
            "dataset": r["dataset"],
            "selectivity_class": r.get("selectivity_class", ""),
            "warhead": r.get("warhead", ""),
            "n_up": r["n_up"],
            "n_down": r["n_down"],
            **{k: round(v, 5) for k, v in m.items()},
            **sb,
            "top_up": ", ".join(r.get("up_genes", [])[:6]),
            "top_dn": ", ".join(r.get("down_genes", [])[:6]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "study4_all_runs.csv", index=False)

    print("\n=== STAGE 4.1A: Genetic HDAC Isoforms on 425S (rpe1) ===")
    gen = df[(df["stage"] == "S4_Iso_Genetic") & (df["kind"].isin(["single_kd_425s", "combo_kd_425s"]))].sort_values("raw_steer_score", ascending=False)
    print(gen[["pert_name", "kind", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]].to_string(index=False))

    print("\n=== STAGE 4.1B: 22 HDAC Compounds on 425S (tahoe) ===")
    drg = df[df["kind"] == "drug_425s"].sort_values("raw_steer_score", ascending=False)
    print(drg[["pert_name", "selectivity_class", "warhead", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]].to_string(index=False))

    print("\n=== STAGE 4.3: Human FKBP10 & COL1A2 Bone Transfer ===")
    gt = df[df["stage"] == "S4_Genotypes"].sort_values(["context_id", "raw_steer_score"], ascending=[True, False])
    print(gt[["context_id", "pert_name", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]].to_string(index=False))

    print("\n=== STAGE 4.4: Cross-Organ Safety Burden (K562 & Healthy Blood) ===")
    sf = df[df["stage"] == "S4_Safety"].sort_values(["kind", "safety_stress_pos_mean"], ascending=[True, True])
    print(sf[["kind", "pert_name", "safety_stress_pos_mean", "safety_mean_abs_shift", "safety_n_active", "top_up"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "isoforms_genetic", "isoforms_drugs", "genotypes_safety", "analyze"], default="all")
    args = parser.parse_args()
    S4_CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "analyze":
        analyze()
        return

    runner = CellGemmaLocalRunner(load_llm=True)
    done = load_done()
    if args.stage in ("all", "isoforms_genetic"):
        run_isoforms_genetic(runner, done)
    if args.stage in ("all", "isoforms_drugs"):
        run_isoforms_drugs(runner, done)
    if args.stage in ("all", "genotypes_safety"):
        run_genotypes_and_safety(runner, done)
    analyze()


if __name__ == "__main__":
    main()
