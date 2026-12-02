"""Generate publication-grade figures for Study 4:
  - s4_fig1_hdac_isoform_deconvolution
  - s4_fig2_3d_vina_docking_and_strain
  - s4_fig3_cross_genotype_generalization
  - s4_fig4_safety_and_scorecard
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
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

SEL_COLORS = {
    "Pan-HDAC": "#e7298a",
    "HDAC6-Selective": "#1b9e77",
    "ClassI-HDAC1/3": "#386cb0",
    "ClassI-HDAC1/2/3": "#386cb0",
    "ClassI-HDAC1/2/3/10": "#386cb0",
    "ClassI-HDAC1/2": "#386cb0",
    "HDAC3-Selective": "#7570b3",
    "HDAC8-Selective": "#a6761d",
    "Study2_Lead_Meta": "#d95f02",
    "Study2_Lead_NonHydroxamate": "#66a61e",
    "Study2_Lead_Fluoro": "#d95f02",
    "Study2_NegControl": "#7f8c8d",
    "Study2_Chimera_Lead": "#e6ab02",
    "Bone-Targeted_HDACi": "#08519c",
    "Bone-Targeted_HDAC6i": "#2171b5",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png / .pdf")


def fig1_isoform_deconvolution(runs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Genetic HDAC Isoform KDs & Combos
    ax = axes[0]
    gen = runs[(runs["stage"] == "S4_Iso_Genetic") & (runs["kind"].isin(["single_kd_425s", "combo_kd_425s"]))].sort_values("raw_steer_score", ascending=True)
    cols = ["#d95f02" if k == "combo_kd_425s" else "#386cb0" for k in gen["kind"]]
    ax.barh(gen["pert_name"], gen["raw_steer_score"], color=cols, alpha=0.9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("OI Steering Score ($S_{\\mathrm{steer}}$)")
    ax.set_title("A. Genetic HDAC1–11 & Pairwise KDs (425S)")
    ax.tick_params(axis="y", labelsize=7.5)
    leg_a = [
        plt.Rectangle((0, 0), 1, 1, color="#386cb0", label="Single KD (425S)"),
        plt.Rectangle((0, 0), 1, 1, color="#d95f02", label="Isoform Pairwise KD"),
    ]
    ax.legend(handles=leg_a, frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: 22-Compound Pharmacological Isoform Screen
    ax = axes[1]
    drg = runs[runs["kind"] == "drug_425s"].sort_values("raw_steer_score", ascending=True)
    bcols = [SEL_COLORS.get(c, "#666666") for c in drg["selectivity_class"]]
    ax.barh(drg["pert_name"], drg["raw_steer_score"], color=bcols, alpha=0.9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("OI Steering Score ($S_{\\mathrm{steer}}$)")
    ax.set_title("B. 22-Compound Isoform & Prodrug Screen")
    ax.tick_params(axis="y", labelsize=7)
    leg_b = [
        plt.Rectangle((0, 0), 1, 1, color="#e7298a", label="Pan-HDAC"),
        plt.Rectangle((0, 0), 1, 1, color="#d95f02", label="Panobinostat Analog"),
        plt.Rectangle((0, 0), 1, 1, color="#1b9e77", label="HDAC6-Selective"),
        plt.Rectangle((0, 0), 1, 1, color="#386cb0", label="Class I / HDAC3"),
        plt.Rectangle((0, 0), 1, 1, color="#66a61e", label="Non-Hydroxamate"),
        plt.Rectangle((0, 0), 1, 1, color="#08519c", label="Bone-Targeted Prodrug"),
    ]
    ax.legend(handles=leg_b, frameon=False, fontsize=6.8, loc="lower right")

    # Panel C: Biological Replicate Paired Conditioning (WT vs 425S)
    ax = axes[2]
    reps = runs[runs["kind"].isin(["drug_replicate", "hdac6_replicate"])].copy()
    reps["group"] = ["WT (n=4)" if "WT" in c else "425S OI (n=4)" for c in reps["context_id"]]
    agents = reps["pert_name"].unique().tolist()
    wt_m, wt_s, oi_m, oi_s = [], [], [], []
    for ag in agents:
        sub = reps[reps["pert_name"] == ag]
        w = sub.loc[sub["group"] == "WT (n=4)", "raw_steer_score"].values
        o = sub.loc[sub["group"] == "425S OI (n=4)", "raw_steer_score"].values
        wt_m.append(float(w.mean())); wt_s.append(float(w.std(ddof=1)) if len(w) > 1 else 0.0)
        oi_m.append(float(o.mean())); oi_s.append(float(o.std(ddof=1)) if len(o) > 1 else 0.0)
    x = np.arange(len(agents))
    ax.bar(x - 0.18, wt_m, yerr=wt_s, width=0.35, capsize=3, color="#9ecae1", edgecolor="#3182bd", label="WT Fibroblast (n=4)")
    ax.bar(x + 0.18, oi_m, yerr=oi_s, width=0.35, capsize=3, color="#1b9e77", alpha=0.88, label="425S OI Fibroblast (n=4)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_CHEMBL3527526", "").replace("_", " ") for a in agents], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("OI Steering Score ($S_{\\mathrm{steer}}$)")
    ax.set_title("C. Replicate WT vs. OI Selectivity Check")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "s4_fig1_hdac_isoform_deconvolution")


def fig2_docking_physics(score_df: pd.DataFrame) -> None:
    d = score_df.dropna(subset=["hdac6_vina_kcal", "hdac1_vina_kcal"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: 3D Vina HDAC1 vs HDAC6 Binding Affinity (zoomed on active binders; note Romidepsin +10.20 clash)
    ax = axes[0]
    d_zoom = d[d["hdac1_vina_kcal"] < 0].copy()
    lims = [-10.7, -6.3]
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.6, label="$\\Delta G_6 = \\Delta G_1$")
    sc = ax.scatter(
        d_zoom["hdac1_vina_kcal"], d_zoom["hdac6_vina_kcal"],
        c=d_zoom["raw_steer_score"], cmap="PiYG", vmin=-0.1, vmax=0.35,
        s=80, edgecolors="black", linewidths=0.6,
    )
    offsets_a = {
        "Panobinostat": (5, -2),
        "Pano_Meta": (-68, -10),
        "Pano_Acid": (-62, 6),
        "Pano_5F_Indole": (5, 3),
        "Vorinostat": (5, 4),
        "CBZ_Hydroxamate": (5, -8),
        "Ricolinostat": (4, 6),
        "Nexturastat A": (5, -6),
        "Mocetinostat": (5, 4),
        "Tubastatin A": (-68, -6),
    }
    show_a = d_zoom.sort_values("raw_steer_score", ascending=False).head(8)["compound_name"].tolist() + ["Mocetinostat", "Tubastatin A"]
    for _, r in d_zoom.iterrows():
        if r["compound_name"] not in show_a:
            continue
        lbl = r["compound_name"].replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "")
        dx, dy = offsets_a.get(lbl, (4, 4))
        ax.annotate(lbl, xy=(r["hdac1_vina_kcal"], r["hdac6_vina_kcal"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.8,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="gray", alpha=0.6))
    ax.text(0.97, 0.04, "Romidepsin HDAC1=+10.20 kcal/mol\n(unreduced disulfide clash, off-scale)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, style="italic", color="#555555")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("HDAC1 (12GR) Vina Score (kcal/mol)")
    ax.set_ylabel("HDAC6 CD2 (5EDU) Vina Score (kcal/mol)")
    ax.set_title("A. 3D Vina Affinity: HDAC1 vs. HDAC6")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("CellGemma $S_{\\mathrm{steer}}$", fontsize=8)

    # Panel B: Zn2+ Distance vs Conformational Strain in HDAC6 (5EDU)
    ax = axes[1]
    d2 = d.dropna(subset=["hdac6_min_dZn_A", "hdac6_strain_kcal"]).copy()
    ax.axvline(2.8, color="#1b9e77", ls=":", lw=0.9, label="Zn2+ coordination (<2.8 Å)")
    ax.axhline(5.0, color="#d95f02", ls=":", lw=0.9, label="Low-strain cutoff (<5 kcal/mol)")
    ax.scatter(
        d2["hdac6_min_dZn_A"], d2["hdac6_strain_kcal"],
        c=d2["raw_steer_score"], cmap="PiYG", vmin=-0.1, vmax=0.35,
        s=80, edgecolors="black", linewidths=0.6,
    )
    offsets_b = {
        "Panobinostat": (6, 7),
        "Pano_5F_Indole": (8, -9),
        "Pano_Meta": (6, 2),
        "Pano_Acid": (-58, 6),
        "Vorinostat": (6, 3),
        "Tubastatin A": (-50, 8),
        "Ricolinostat": (-45, 7),
        "CBZ_Hydroxamate": (-72, -10),
    }
    show_b = d2.sort_values("raw_steer_score", ascending=False).head(7)["compound_name"].tolist() + ["Tubastatin A"]
    for _, r in d2.iterrows():
        if r["compound_name"] not in show_b:
            continue
        lbl = r["compound_name"].replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "")
        dx, dy = offsets_b.get(lbl, (4, 4))
        ax.annotate(lbl, xy=(r["hdac6_min_dZn_A"], r["hdac6_strain_kcal"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.8,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="gray", alpha=0.6))
    ax.set_xlabel("Docked Min Heavy-Atom Distance to HDAC6 $\\mathrm{Zn}^{2+}$ (Å)")
    ax.set_ylabel("Bound Ligand Conformational Strain ($\\Delta E_{\\mathrm{strain}}$, kcal/mol)")
    ax.set_title("B. HDAC6 Catalytic $\\mathrm{Zn}^{2+}$ Geometry vs. Strain")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    # Panel C: Negative Vina Affinity (-dG HDAC6) vs CellGemma OI Steering
    ax = axes[2]
    ax.scatter(
        -d["hdac6_vina_kcal"], d["raw_steer_score"],
        c=[SEL_COLORS.get(c, "#666666") for c in d["selectivity_class"]],
        s=80, edgecolors="white", linewidths=0.6, alpha=0.9,
    )
    offsets_c = {
        "Panobinostat": (-55, -2),
        "Pano_Meta": (-48, 5),
        "Pano_Acid": (5, 4),
        "Pano_5F_Indole": (-62, -10),
        "Vorinostat": (5, 4),
        "CBZ_Hydroxamate": (-48, 8),
        "Ricolinostat": (-15, 11),
        "Nexturastat A": (6, -9),
        "Tubastatin A": (-58, -8),
    }
    show_c = d.sort_values("raw_steer_score", ascending=False).head(8)["compound_name"].tolist() + ["Tubastatin A"]
    for _, r in d.iterrows():
        if r["compound_name"] not in show_c:
            continue
        lbl = r["compound_name"].replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "")
        dx, dy = offsets_c.get(lbl, (4, 4))
        ax.annotate(lbl, xy=(-r["hdac6_vina_kcal"], r["raw_steer_score"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.8,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="gray", alpha=0.6))
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("HDAC6 Predicted Affinity ($-\\Delta G_{\\mathrm{dock}}$, kcal/mol)")
    ax.set_ylabel("CellGemma OI Steering ($S_{\\mathrm{steer}}$)")
    ax.set_title("C. 3D Receptor Binding vs. Transcriptomic Steering")

    fig.tight_layout()
    save_fig(fig, "s4_fig2_3d_vina_docking_and_strain")


def fig3_cross_genotype(cmap_df: pd.DataFrame, runs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Panel A: 5-Cohort CMap Heatmap
    ax = axes[0]
    cm = cmap_df.sort_values("mean_5cohort_inversion", ascending=False).head(15).copy()
    cols = [
        "inv_GSE163812_COL1A1_G425S",
        "inv_GSE160207_COL1A1_Blood",
        "inv_GSE180838_FKBP10_Bone",
        "inv_GSE268601_IFITM5_TypeV",
        "inv_GSE220601_Col1a1Jrt_Bone",
    ]
    hm = cm.set_index("compound_name")[cols]
    hm.columns = ["COL1A1 G425S", "COL1A1 Blood", "FKBP10 Bone", "IFITM5 Type V", "Col1a1Jrt Bone"]
    vmax = 0.014
    im = ax.imshow(hm.values, cmap="PiYG", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels(hm.columns, rotation=28, ha="right", fontsize=8)
    ax.set_yticks(range(len(hm)))
    ax.set_yticklabels([n.replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "") for n in hm.index], fontsize=7.5)
    for i in range(len(hm)):
        for j in range(5):
            v = hm.values[i, j]
            col = "white" if abs(v) > 0.65 * vmax else "black"
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.5, color=col)
    ax.set_title("A. Cross-Genotype Signature Inversion (Top 15 Compounds)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Centered CMap Inversion (+ = rescue)", fontsize=8)

    # Panel B: Direct Patient-State Transfer across COL1A1 G425S, FKBP10 Bone, COL1A2 Bone
    ax = axes[1]
    targets = ["Panobinostat", "Pano_Acid_CHEMBL3527526", "Pano_Meta_CHEMBL4117802", "Tubastatin A", "Ricolinostat", "Alendronate_PanoAcid_RDKit"]
    s425 = runs[(runs["kind"] == "drug_425s") & (runs["pert_name"].isin(targets))].set_index("pert_name")["raw_steer_score"]
    sfkbp = runs[(runs["kind"] == "human_fkbp10_bone") & (runs["pert_name"].isin(targets))].set_index("pert_name")["raw_steer_score"]
    scol2 = runs[(runs["kind"] == "human_col1a2_bone") & (runs["pert_name"].isin(targets))].set_index("pert_name")["raw_steer_score"]

    x = np.arange(len(targets))
    w = 0.25
    ax.bar(x - w, [s425.get(t, np.nan) for t in targets], width=w, color="#1b9e77", label="COL1A1 G425S Fibro (GSE163812)")
    ax.bar(x, [sfkbp.get(t, np.nan) for t in targets], width=w, color="#d95f02", label="FKBP10 Recessive Bone (GSE180838)")
    col2_vals = [scol2.get(t, 0.0) if t in scol2.index else np.nan for t in targets]
    ax.bar(x + w, col2_vals, width=w, color="#386cb0", label="COL1A2 Dominant Bone (GSE180838)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "") for t in targets], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Direct Patient-Conditioned $S_{\\mathrm{steer}}$")
    ax.set_title("B. Direct Transfer to Human FKBP10 & COL1A2 Bone")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "s4_fig3_cross_genotype_generalization")


def fig4_safety_scorecard(runs: pd.DataFrame, score_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: K562 vs Blood Safety Stress Burden
    ax = axes[0]
    sf = runs[runs["stage"] == "S4_Safety"]
    piv = sf.pivot(index="pert_name", columns="kind", values="safety_stress_pos_mean").fillna(0.0)
    piv = piv.sort_values("safety_k562", ascending=True)
    y = np.arange(len(piv))
    ax.barh(y - 0.18, piv["safety_k562"], height=0.34, color="#7570b3", label="K562 Hematopoietic Stress Burden")
    ax.barh(y + 0.18, piv["safety_blood"], height=0.34, color="#e7298a", alpha=0.85, label="Healthy Donor Blood Stress Burden")
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "") for n in piv.index], fontsize=8)
    ax.set_xlabel("Mean Induced Stress/Apoptosis Transcript Delta (18-gene panel)")
    ax.set_title("A. Multi-Organ Safety Burden (Lower = Cleaner)")
    for idx_y, nm in enumerate(piv.index):
        for dx_val, off_y in [(piv.loc[nm, "safety_k562"], -0.18), (piv.loc[nm, "safety_blood"], 0.18)]:
            if dx_val == 0.0:
                ax.text(0.002, idx_y + off_y, "0.000", va="center", ha="left", fontsize=6.8, color="#555555")
    ax.set_xlim(0, max(piv.values.max() * 1.12, 0.14))
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: QED Drug-Likeness vs OI Steering colored by Hydroxamate Alert
    ax = axes[1]
    for wh, col in [("Hydroxamate", "#e7298a"), ("Carboxylic_Acid", "#66a61e"), ("Benzamide", "#386cb0"), ("Cyclic_Depsipeptide", "#7570b3"), ("Bisphosphonate_Amide", "#08519c")]:
        sub = score_df[score_df["warhead"] == wh]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["qed"], sub["raw_steer_score"],
            s=85, color=col, alpha=0.9, edgecolors="white", linewidths=0.7,
            label=wh.replace("_", " "),
        )
    top_lbl = score_df.sort_values("raw_steer_score", ascending=False).head(8)["compound_name"].tolist() + ["Tubastatin A", "Entinostat", "Alendronate_PanoAcid_RDKit"]
    offsets_4b = {
        "Panobinostat": (6, -3),
        "Pano_Meta": (6, 2),
        "Pano_Acid": (6, 2),
        "Pano_5F_Indole": (6, 2),
        "Vorinostat": (6, 2),
        "Ricolinostat": (6, 3),
        "CBZ_Hydroxamate": (-75, 10),
        "Nexturastat A": (-70, -10),
        "Entinostat": (-50, -18),
        "Alendronate_PanoAcid": (5, 6),
        "Tubastatin A": (-52, 7),
    }
    seen = set()
    for _, r in score_df.iterrows():
        nm = r["compound_name"]
        if nm not in top_lbl or nm in seen:
            continue
        seen.add(nm)
        lbl = nm.replace("_CHEMBL4117802", "").replace("_CHEMBL3527526", "").replace("_RDKit", "")
        dx, dy = offsets_4b.get(lbl, (5, 4))
        ax.annotate(lbl, xy=(r["qed"], r["raw_steer_score"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="gray", alpha=0.5))
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("RDKit Quantitative Estimate of Drug-likeness (QED)")
    ax.set_ylabel("CellGemma OI Steering ($S_{\\mathrm{steer}}$)")
    ax.set_title("B. Drug-Likeness vs. Steering by Zinc-Binding Warhead")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "s4_fig4_safety_and_scorecard")


def main() -> None:
    runs = pd.read_csv(RES_DIR / "study4_all_runs.csv")
    cmap_df = pd.read_csv(RES_DIR / "study4_cross_genotype_cmap.csv")
    score_df = pd.read_csv(RES_DIR / "study4_translational_scorecard.csv")

    fig1_isoform_deconvolution(runs)
    fig2_docking_physics(score_df)
    fig3_cross_genotype(cmap_df, runs)
    fig4_safety_scorecard(runs, score_df)


if __name__ == "__main__":
    main()
