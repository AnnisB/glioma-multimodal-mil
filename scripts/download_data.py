"""Download and assemble the TCGA-GBM/LGG multimodal cohort.

Data sources (all open-access, no raw .svs downloads required):
1. Clinical & WHO molecular subtype labels (IDH status + 1p/19q codeletion):
   cBioPortal ``lgggbm_tcga_pub`` (Ceccarelli et al., Cell 2016) + PanCancer
   Atlas tumor location metadata.
2. Compact neuro-oncology / microenvironment RNA-seq panel (log2 RSEM + 1):
   cBioPortal ``gbm_tcga_pan_can_atlas_2018_rna_seq_v2_mrna`` and
   ``lgg_tcga_pan_can_atlas_2018_rna_seq_v2_mrna``.
3. Pre-extracted UNI2-h pathology foundation model tile embeddings (.h5 with
   float16 ``features`` [N, 1536] and spatial ``coords`` [N, 2]):
   Hugging Face ``GarvS2007/UNI2H`` (TCGA-GBM and TCGA-LGG FFPE DX slides).
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.splits import extract_patient_id, extract_tss_code

CBIOPORTAL_API = "https://www.cbioportal.org/api"

# Curated neuro-oncology, glial lineage, RTK/cell-cycle, metabolic, and immune
# microenvironment gene panel (~180 canonical genes, excluding IDH1/IDH2 direct
# mutation loci to focus on broader transcriptomic pathway signatures).
NEURO_ONCOLOGY_GENES: List[str] = [
    # RTK / PI3K / MAPK / Glioma core signaling
    "EGFR", "PDGFRA", "PDGFRB", "MET", "FGFR1", "FGFR2", "FGFR3", "ERBB2", "ERBB3",
    "IGF1R", "KIT", "KDR", "FLT1", "PIK3CA", "PIK3R1", "PIK3CB", "PTEN", "AKT1",
    "AKT2", "AKT3", "MTOR", "TSC1", "TSC2", "NF1", "BRAF", "KRAS", "NRAS", "HRAS",
    "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "STAT3", "JAK2", "SRC", "SHC1", "GRB2",
    # Cell cycle / DNA damage / p53 / RB / Telomere
    "TP53", "MDM2", "MDM4", "CDKN2A", "CDKN2B", "CDKN1A", "CDKN1B", "RB1", "CDK4",
    "CDK6", "CDK2", "CCND1", "CCND2", "CCNE1", "CCNB1", "E2F1", "MKI67", "TOP2A",
    "PCNA", "BIRC5", "AURKA", "AURKB", "PLK1", "CHEK1", "CHEK2", "ATM", "ATR",
    "BRCA1", "BRCA2", "RAD51", "MGMT", "ATRX", "DAXX", "TERT", "H3-3A", "H3-3B",
    # Glial / Neural / Oligodendrocyte / Stemness lineage (Verhaak & Neftel states)
    "SOX2", "SOX4", "SOX9", "SOX10", "OLIG1", "OLIG2", "NKX2-2", "ASCL1", "DLL3",
    "NOTCH1", "NOTCH2", "HES1", "HES5", "NES", "PROM1", "PAX6", "GFAP", "S100B",
    "AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "VIM", "FABP7", "BCAN", "NCAN", "CSPG4",
    "MBP", "PLP1", "MOG", "MAG", "CNP", "SYP", "SYN1", "SNAP25", "RBFOX3", "MAP2",
    "TUBB3", "DCX", "NEUROD1", "GABRA1", "GRIN1", "GRIA2", "SLC17A7", "GAD1",
    # Mesenchymal / Hypoxia / Angiogenesis / ECM
    "CHI3L1", "CD44", "SERPINE1", "TIMP1", "FN1", "COL1A1", "COL1A2", "COL3A1",
    "COL4A1", "MMP2", "MMP9", "MMP14", "LOX", "LOXL2", "POSTN", "TNC", "SPP1",
    "VEGFA", "VEGFB", "ANGPT2", "HIF1A", "EPAS1", "CA9", "LDHA", "PGK1", "HK2",
    "PKM", "SLC2A1", "SLC2A3", "P4HA1", "ADM", "NDRG1", "BNIP3", "ANXA1", "ANXA2",
    "TGFB1", "TGFBR2", "SMAD3", "CTGF", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "WWTR1",
    # Immune / Microglia / Macrophage / Interferon microenvironment
    "PTPRC", "CD68", "CD163", "MRC1", "AIF1", "TMEM119", "P2RY12", "CX3CR1", "CSF1R",
    "ITGAM", "ITGAX", "CD14", "CD86", "HLA-DRA", "HLA-DRB1", "HLA-A", "HLA-B", "B2M",
    "CD3D", "CD3E", "CD4", "CD8A", "FOXP3", "GZMA", "GZMB", "PRF1", "NKG7", "MS4A1",
    "CD274", "PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "IDO1", "IL6", "IL10",
    "TNF", "IFNG", "CCL2", "CCL5", "CXCL9", "CXCL10", "CXCL12", "CXCR4", "STAT1",
    "IRF1", "ISG15", "MX1", "OAS1", "C1QA", "C1QB", "C3", "TREM2", "APOE",
]

SUBTYPE_MAP: Dict[str, int] = {
    "IDHwt": 0,
    "IDHmut-non-codel": 1,
    "IDHmut-codel": 2,
}
SUBTYPE_NAMES: Dict[int, str] = {
    0: "IDH-wt",
    1: "IDH-mut non-codel",
    2: "IDH-mut codel",
}


def fetch_cbioportal_clinical() -> pd.DataFrame:
    """Fetch Ceccarelli et al. (Cell 2016) clinical + molecular subtype table."""
    print("Fetching clinical and WHO molecular labels from cBioPortal (lgggbm_tcga_pub)...")
    records: List[Dict[str, str]] = []
    for data_type in ("PATIENT", "SAMPLE"):
        url = f"{CBIOPORTAL_API}/studies/lgggbm_tcga_pub/clinical-data"
        resp = requests.get(
            url,
            params={"clinicalDataType": data_type, "projection": "DETAILED", "pageSize": 100000},
            timeout=60,
        )
        resp.raise_for_status()
        records.extend(resp.json())

    raw = pd.DataFrame(records)
    # Pivot to one row per patient_id (keeping first non-null sample value when sample-level)
    raw = raw.dropna(subset=["patientId", "clinicalAttributeId", "value"])
    pivot = (
        raw.sort_values(["patientId", "clinicalAttributeId"])
        .drop_duplicates(subset=["patientId", "clinicalAttributeId"], keep="first")
        .pivot(index="patientId", columns="clinicalAttributeId", values="value")
        .reset_index()
        .rename(columns={"patientId": "patient_id"})
    )

    # Fetch tumor location from PanCancer Atlas studies if available
    loc_rows: List[Tuple[str, str]] = []
    for study in ("gbm_tcga_pan_can_atlas_2018", "lgg_tcga_pan_can_atlas_2018"):
        try:
            r = requests.get(
                f"{CBIOPORTAL_API}/studies/{study}/clinical-data",
                params={"clinicalDataType": "PATIENT", "attributeId": "PRIMARY_TUMOR_SITE", "pageSize": 50000},
                timeout=30,
            )
            if r.ok:
                for item in r.json():
                    if item.get("clinicalAttributeId") in {
                        "PRIMARY_TUMOR_SITE",
                        "TUMOR_SITE",
                        "ANATOMIC_NEOPLASM_SUBDIVISION",
                    } and item.get("value"):
                        loc_rows.append((item["patientId"], item["value"]))
        except Exception:
            pass
    if loc_rows:
        loc_df = pd.DataFrame(loc_rows, columns=["patient_id", "tumor_location"]).drop_duplicates("patient_id")
        pivot = pivot.merge(loc_df, on="patient_id", how="left")
    else:
        pivot["tumor_location"] = np.nan

    # Standardize columns
    out = pd.DataFrame()
    out["patient_id"] = pivot["patient_id"].astype(str)
    out["tss_code"] = out["patient_id"].map(extract_tss_code)
    out["study"] = pivot.get("STUDY", pd.Series(index=pivot.index, dtype=object))
    out["idh_codel_subtype"] = pivot.get("IDH_CODEL_SUBTYPE", pd.Series(index=pivot.index, dtype=object))
    out["idh_status"] = pivot.get("IDH_STATUS", pd.Series(index=pivot.index, dtype=object))
    out["age_at_diagnosis"] = pd.to_numeric(pivot.get("AGE"), errors="coerce")
    out["sex"] = pivot.get("SEX", pd.Series(index=pivot.index, dtype=object))
    out["kps"] = pd.to_numeric(pivot.get("KARNOFSKY_PERFORMANCE_SCORE"), errors="coerce")
    out["tumor_location"] = pivot.get("tumor_location", pd.Series(index=pivot.index, dtype=object))
    out["mgmt_status"] = pivot.get("MGMT_PROMOTER_STATUS", pd.Series(index=pivot.index, dtype=object))
    out["grade_reference_only"] = pivot.get("GRADE", pd.Series(index=pivot.index, dtype=object))
    out["histology_reference_only"] = pivot.get("HISTOLOGICAL_DIAGNOSIS", pd.Series(index=pivot.index, dtype=object))

    # Map to 3 WHO molecular classes
    out["label"] = out["idh_codel_subtype"].map(SUBTYPE_MAP)
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    out["label_name"] = out["label"].map(SUBTYPE_NAMES)

    print(
        f"Loaded {len(out)} labeled patients from cBioPortal "
        f"({out['tss_code'].nunique()} TSS hospitals): "
        + ", ".join(f"{SUBTYPE_NAMES[k]}={int((out['label'] == k).sum())}" for k in (0, 1, 2))
    )
    return out.reset_index(drop=True)


def fetch_cbioportal_rna(patient_ids: List[str], genes: List[str]) -> pd.DataFrame:
    """Fetch log2(RSEM + 1) expression for a curated neuro-oncology gene panel."""
    print(f"Resolving {len(genes)} gene symbols via cBioPortal...")
    resp = requests.post(
        f"{CBIOPORTAL_API}/genes/fetch",
        params={"geneIdType": "HUGO_GENE_SYMBOL"},
        json=genes,
        timeout=60,
    )
    resp.raise_for_status()
    gene_info = resp.json()
    entrez_to_symbol = {int(g["entrezGeneId"]): str(g["hugoGeneSymbol"]) for g in gene_info}
    entrez_ids = sorted(entrez_to_symbol.keys())
    print(f"Resolved {len(entrez_ids)} / {len(genes)} genes to Entrez IDs.")

    target_set = set(patient_ids)
    frames: List[pd.DataFrame] = []

    for study, profile in [
        ("gbm_tcga_pan_can_atlas_2018", "gbm_tcga_pan_can_atlas_2018_rna_seq_v2_mrna"),
        ("lgg_tcga_pan_can_atlas_2018", "lgg_tcga_pan_can_atlas_2018_rna_seq_v2_mrna"),
    ]:
        # Fetch sample list for this study
        s_resp = requests.get(
            f"{CBIOPORTAL_API}/studies/{study}/samples",
            params={"pageSize": 10000},
            timeout=60,
        )
        s_resp.raise_for_status()
        samples = [
            s["sampleId"]
            for s in s_resp.json()
            if s["patientId"] in target_set
        ]
        if not samples:
            continue

        # Query in chunks of 60 genes for fast, reliable responses
        rows: List[Tuple[str, str, float]] = []
        chunk_size = 60
        for i in range(0, len(entrez_ids), chunk_size):
            chunk = entrez_ids[i : i + chunk_size]
            m_resp = requests.post(
                f"{CBIOPORTAL_API}/molecular-profiles/{profile}/molecular-data/fetch",
                json={"sampleIds": samples, "entrezGeneIds": chunk},
                timeout=90,
            )
            m_resp.raise_for_status()
            for rec in m_resp.json():
                val = rec.get("value")
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                pid = str(rec["patientId"])
                sym = entrez_to_symbol.get(int(rec["entrezGeneId"]))
                if sym is not None:
                    rows.append((pid, sym, float(val)))

        if rows:
            df_part = pd.DataFrame(rows, columns=["patient_id", "gene", "value"])
            # Log2(RSEM + 1) transform and average across duplicate samples if any
            df_part["value"] = np.log2(np.maximum(df_part["value"].to_numpy(dtype=np.float64), 0.0) + 1.0)
            piv = df_part.pivot_table(index="patient_id", columns="gene", values="value", aggfunc="mean")
            frames.append(piv)
            print(f"  {study}: retrieved RNA-seq for {piv.shape[0]} patients x {piv.shape[1]} genes")

    if not frames:
        return pd.DataFrame()

    rna_df = pd.concat(frames, axis=0)
    rna_df = rna_df.groupby(level=0).mean()
    print(f"Combined RNA-seq matrix: {rna_df.shape[0]} patients x {rna_df.shape[1]} genes")
    return rna_df


def list_matched_hf_slides(
    repo_id: str,
    clinical_df: pd.DataFrame,
    max_slides_per_patient: int = 1,
) -> pd.DataFrame:
    """List available UNI2-h .h5 slides on HF and match to labeled TCGA patients."""
    api = HfApi()
    labeled_pids = set(clinical_df["patient_id"].tolist())
    records: List[Dict[str, object]] = []

    for project in ("TCGA-GBM", "TCGA-LGG"):
        items = list(api.list_repo_tree(repo_id, path_in_repo=project, repo_type="dataset"))
        for it in items:
            path = getattr(it, "path", "")
            if not path.endswith(".h5"):
                continue
            slide_id = Path(path).stem
            try:
                pid = extract_patient_id(slide_id)
            except ValueError:
                continue
            if pid not in labeled_pids:
                continue
            # Prefer DX1 primary diagnostic slide first, then ascending barcode order
            is_dx1 = 0 if "-DX1" in slide_id.upper() else 1
            records.append(
                {
                    "project": project,
                    "hf_path": path,
                    "slide_id": slide_id,
                    "patient_id": pid,
                    "size_bytes": int(getattr(it, "size", 0) or 0),
                    "dx_priority": is_dx1,
                }
            )

    slides_df = pd.DataFrame(records)
    slides_df = slides_df.sort_values(["patient_id", "dx_priority", "slide_id"]).reset_index(drop=True)
    if max_slides_per_patient > 0:
        slides_df = (
            slides_df.groupby("patient_id", sort=False)
            .head(max_slides_per_patient)
            .reset_index(drop=True)
        )
    return slides_df.drop(columns=["dx_priority"])


def download_h5_slides(
    repo_id: str,
    slides_df: pd.DataFrame,
    dest_dir: Path,
    workers: int = 8,
) -> List[str]:
    """Download matched .h5 slides in parallel with local resume support."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_paths: Dict[str, str] = {}
    to_download: List[Tuple[str, Path]] = []

    for row in slides_df.itertuples(index=False):
        target = dest_dir / str(row.hf_path)
        if target.exists() and target.stat().st_size > 1024:
            local_paths[str(row.slide_id)] = str(target.relative_to(REPO_ROOT).as_posix())
        else:
            to_download.append((str(row.hf_path), target))

    print(
        f"Slides already present: {len(local_paths)} | "
        f"To download: {len(to_download)}"
    )

    def _fetch_one(hf_path: str) -> Tuple[str, str]:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=hf_path,
            repo_type="dataset",
            local_dir=str(dest_dir),
        )
        slide_id = Path(hf_path).stem
        rel = Path(downloaded).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        return slide_id, rel

    failed: List[Tuple[str, str]] = []
    if to_download:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_fetch_one, hf_p): hf_p for hf_p, _ in to_download}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading UNI2-h .h5", unit="slide"):
                hf_p = futures[fut]
                try:
                    sid, rel = fut.result()
                    local_paths[sid] = rel
                except Exception as exc:
                    failed.append((hf_p, str(exc)))

    if failed:
        print(f"WARNING: {len(failed)} slides failed to download (first 5): {failed[:5]}")

    return [local_paths.get(sid, "") for sid in slides_df["slide_id"].tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TCGA-GBM/LGG multimodal cohort.")
    parser.add_argument("--hf-repo", type=str, default="GarvS2007/UNI2H")
    parser.add_argument("--max-slides-per-patient", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Inspect cohort & sizes without downloading .h5 files.")
    parser.add_argument("--require-rna", action="store_true", help="Keep only patients with both WSI and RNA-seq.")
    args = parser.parse_args()

    processed_dir = REPO_ROOT / "data" / "processed"
    emb_dir = REPO_ROOT / "data" / "embeddings"
    processed_dir.mkdir(parents=True, exist_ok=True)

    clinical_df = fetch_cbioportal_clinical()
    slides_df = list_matched_hf_slides(
        args.hf_repo, clinical_df, max_slides_per_patient=args.max_slides_per_patient
    )

    cohort = slides_df.merge(clinical_df, on="patient_id", how="inner")
    rna_df = fetch_cbioportal_rna(cohort["patient_id"].unique().tolist(), NEURO_ONCOLOGY_GENES)
    if not rna_df.empty:
        cohort["has_rna"] = cohort["patient_id"].isin(set(rna_df.index))
        if args.require_rna:
            cohort = cohort[cohort["has_rna"]].reset_index(drop=True)
    else:
        cohort["has_rna"] = False

    total_gb = cohort["size_bytes"].sum() / (1024 ** 3)
    print("\n=== Matched Multimodal Cohort Summary ===")
    print(f"Unique patients: {cohort['patient_id'].nunique()}")
    print(f"Total slides:    {len(cohort)}")
    print(f"Unique TSS:      {cohort['tss_code'].nunique()}")
    print(f"Patients w/ RNA: {int(cohort.drop_duplicates('patient_id')['has_rna'].sum())}")
    print(f"Total .h5 size:  {total_gb:.2f} GB")
    for k, name in SUBTYPE_NAMES.items():
        n_k = int((cohort.drop_duplicates("patient_id")["label"] == k).sum())
        print(f"  Class {k} ({name:18s}): {n_k} patients")

    # Check non-null clinical coverage
    for col in ("age_at_diagnosis", "sex", "kps", "tumor_location"):
        cov = float(cohort.drop_duplicates("patient_id")[col].notna().mean() * 100.0)
        print(f"  Clinical coverage [{col:16s}]: {cov:.1f}%")

    if args.dry_run:
        print("\nDry run complete (no .h5 files downloaded).")
        return

    if not rna_df.empty:
        rna_out = processed_dir / "rna_features.csv"
        rna_df.to_csv(rna_out)
        print(f"Saved RNA-seq matrix to {rna_out}")

    local_rel_paths = download_h5_slides(
        args.hf_repo, cohort, dest_dir=emb_dir, workers=args.workers
    )
    cohort["embedding_path"] = local_rel_paths
    cohort = cohort[cohort["embedding_path"] != ""].reset_index(drop=True)

    meta_out = processed_dir / "cohort_metadata.csv"
    cohort.to_csv(meta_out, index=False)
    print(f"Saved cohort metadata ({len(cohort)} slides, {cohort['patient_id'].nunique()} patients) to {meta_out}")


if __name__ == "__main__":
    main()
