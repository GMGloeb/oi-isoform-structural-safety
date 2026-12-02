"""Study 4 Step 4.1A: Preprocess three cross-genotype OI GEO cohorts:
1. GSE180838 (Homo sapiens): Pediatric OI bone biopsies carrying COL1A1, COL1A2, and FKBP10 variants vs. controls
2. GSE268601 (Mus musculus -> HGNC orthologs): IFITM5 (OI Type V) whole bone vs. WT
3. GSE220601 (Mus musculus -> HGNC orthologs): Severe dominant Col1a1Jrt/+ tibia (and Sost-/-) vs. WT
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
S4_GEO = BASE / "data" / "geo_oi_s4"


def map_mouse_ensembl_to_human(ens_ids: list[str]) -> dict[str, str]:
    """Query MyGene.info in batches to map mouse ENSMUSG IDs to human HGNC uppercase symbols via homologene/symbol."""
    cache_path = S4_GEO / "mouse_to_human_symbol_cache.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    mapping: dict[str, str] = {}
    batch_size = 500
    for i in range(0, len(ens_ids), batch_size):
        chunk = ens_ids[i : i + batch_size]
        r = requests.post(
            "https://mygene.info/v3/query",
            json={"q": chunk, "scopes": "ensembl.gene", "fields": "symbol"},
            params={"species": "mouse"},
            timeout=30,
        )
        if r.status_code != 200:
            continue
        for item in r.json():
            q = item.get("query")
            sym = item.get("symbol")
            if q and sym and q not in mapping:
                # Mouse symbols uppercase match ~95% of human HGNC symbols directly
                mapping[q] = str(sym).upper()
    cache_path.write_text(json.dumps(mapping))
    return mapping


def process_gse180838() -> None:
    df = pd.read_excel(S4_GEO / "GSE180838_FKBP10.fkpm.xlsx", sheet_name=0)
    df["gene"] = df["gene_short_name"].astype(str).str.upper()
    sample_cols = ["B1", "B2", "B8", "B10", "B11", "B13"]
    mat = df.groupby("gene")[sample_cols].sum()
    log_fpkm = np.log2(mat + 1.0)
    ctrl_cols = ["B1", "B2"]
    fkbp10_cols = ["B10", "B11"]
    all_oi_cols = ["B8", "B10", "B11", "B13"]
    keep = mat.mean(axis=1) >= 0.5

    lfc_fkbp = log_fpkm.loc[keep, fkbp10_cols].mean(axis=1) - log_fpkm.loc[keep, ctrl_cols].mean(axis=1)
    lfc_all_oi = log_fpkm.loc[keep, all_oi_cols].mean(axis=1) - log_fpkm.loc[keep, ctrl_cols].mean(axis=1)
    lfc_col1a2 = log_fpkm.loc[keep, "B8"] - log_fpkm.loc[keep, ctrl_cols].mean(axis=1)
    lfc_col1a1 = log_fpkm.loc[keep, "B13"] - log_fpkm.loc[keep, ctrl_cols].mean(axis=1)
    p_all = stats.ttest_ind(log_fpkm.loc[keep, all_oi_cols].values, log_fpkm.loc[keep, ctrl_cols].values, axis=1, equal_var=False).pvalue

    de = pd.DataFrame({
        "gene": lfc_all_oi.index,
        "mean_fpkm_ctrl": mat.loc[keep, ctrl_cols].mean(axis=1).values,
        "mean_fpkm_fkbp10": mat.loc[keep, fkbp10_cols].mean(axis=1).values,
        "log2fc_fkbp10_vs_ctrl": lfc_fkbp.values,
        "log2fc_col1a2_vs_ctrl": lfc_col1a2.values,
        "log2fc_col1a1_vs_ctrl": lfc_col1a1.values,
        "log2fc_all_oi_vs_ctrl": lfc_all_oi.values,
        "pval_all_oi_vs_ctrl": p_all,
    })
    de.to_csv(S4_GEO / "GSE180838_de_summary.csv", index=False)

    base_df = pd.DataFrame({
        "gene": mat.index,
        "ctrl_bone_mean": mat[ctrl_cols].mean(axis=1).values,
        "oi_fkbp10_mean": mat[fkbp10_cols].mean(axis=1).values,
        "oi_col1a2_b8": mat["B8"].values,
        "oi_col1a1_b13": mat["B13"].values,
        "oi_fkbp10_b10": mat["B10"].values,
        "oi_fkbp10_b11": mat["B11"].values,
    })
    base_df.to_csv(S4_GEO / "GSE180838_baseline_profiles.csv", index=False)
    print(f"[GSE180838 Human Bone OI] Saved {len(de)} genes; sig all_oi (p<0.05) = {(de['pval_all_oi_vs_ctrl'] < 0.05).sum()}")


def process_gse268601() -> None:
    df = pd.read_excel(S4_GEO / "GSE268601_Processed_Data.xlsx", sheet_name=0)
    ens_ids = df["Gene"].astype(str).tolist()
    ens_map = map_mouse_ensembl_to_human(ens_ids)
    df["gene"] = df["Gene"].astype(str).map(ens_map)
    df = df.dropna(subset=["gene"])
    ctrl_cols = [1785, 1793, 1828]
    mut_cols = [1731, 1794, 1829]
    mat = df.groupby("gene")[ctrl_cols + mut_cols].sum()
    lib = mat.sum(axis=0)
    cpm = mat.div(lib, axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    keep = cpm.mean(axis=1) >= 1.0

    lfc = log_cpm.loc[keep, mut_cols].mean(axis=1) - log_cpm.loc[keep, ctrl_cols].mean(axis=1)
    p = stats.ttest_ind(log_cpm.loc[keep, mut_cols].values, log_cpm.loc[keep, ctrl_cols].values, axis=1, equal_var=False).pvalue
    de = pd.DataFrame({
        "gene": lfc.index,
        "mean_cpm_wt": cpm.loc[keep, ctrl_cols].mean(axis=1).values,
        "mean_cpm_ifitm5": cpm.loc[keep, mut_cols].mean(axis=1).values,
        "log2fc_ifitm5_vs_wt": lfc.values,
        "pval_ifitm5": p,
    })
    de.to_csv(S4_GEO / "GSE268601_de_summary.csv", index=False)
    print(f"[GSE268601 IFITM5 Type V OI] Saved {len(de)} genes; sig (p<0.05) = {(de['pval_ifitm5'] < 0.05).sum()}")


def process_gse220601() -> None:
    df = pd.read_csv(S4_GEO / "GSE220601_rawCountMatrix.csv.gz")
    df["gene"] = df["Symbol"].astype(str).str.upper()
    wt_cols = ["2173WT", "2179WT", "2182WT", "2189WT"]
    oi_cols = ["2174OI", "2175OI", "2181OI", "2187OI"]
    soi_cols = ["2167SOI", "2168SOI", "2183SOI", "2195SOI"]
    mat = df.groupby("gene")[wt_cols + oi_cols + soi_cols].sum()
    lib = mat.sum(axis=0)
    cpm = mat.div(lib, axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    keep = cpm.mean(axis=1) >= 1.0

    lfc_oi = log_cpm.loc[keep, oi_cols].mean(axis=1) - log_cpm.loc[keep, wt_cols].mean(axis=1)
    lfc_sost_rescue = log_cpm.loc[keep, soi_cols].mean(axis=1) - log_cpm.loc[keep, oi_cols].mean(axis=1)
    p_oi = stats.ttest_ind(log_cpm.loc[keep, oi_cols].values, log_cpm.loc[keep, wt_cols].values, axis=1, equal_var=False).pvalue
    p_sost = stats.ttest_ind(log_cpm.loc[keep, soi_cols].values, log_cpm.loc[keep, oi_cols].values, axis=1, equal_var=False).pvalue
    de = pd.DataFrame({
        "gene": lfc_oi.index,
        "mean_cpm_wt": cpm.loc[keep, wt_cols].mean(axis=1).values,
        "mean_cpm_oi": cpm.loc[keep, oi_cols].mean(axis=1).values,
        "log2fc_col1a1jrt_vs_wt": lfc_oi.values,
        "pval_col1a1jrt": p_oi,
        "log2fc_sost_ko_rescue_in_oi": lfc_sost_rescue.values,
        "pval_sost_rescue": p_sost,
    })
    de.to_csv(S4_GEO / "GSE220601_de_summary.csv", index=False)
    print(f"[GSE220601 Col1a1Jrt/+ Bone OI] Saved {len(de)} genes; sig (p<0.05) = {(de['pval_col1a1jrt'] < 0.05).sum()}")


if __name__ == "__main__":
    process_gse180838()
    process_gse268601()
    process_gse220601()
