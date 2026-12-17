"""Run the complete multi-seed unimodal vs multimodal benchmark under TSS splits.

Executes:
  1. Deterministic hospital-level (TCGA TSS) split generation and leakage checks.
  2. Shared float16 preload of pre-extracted UNI2-h slide embeddings.
  3. Multi-seed ablation across unimodal and multimodal architectures.
  4. Post-hoc Temperature Scaling, Risk-Coverage / AUGRC, and Split Conformal
     Prediction on strictly unseen test hospitals.
  5. Extraction of per-tile spatial attention weights on representative unseen
     test slides for explainability heatmaps.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

# Allow running directly as `python scripts/run_benchmark.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import (
    fit_tabular_preprocessor,
    load_slide_embeddings,
    transform_tabular_features,
)
from src.data.splits import (
    create_tss_splits,
    format_split_table,
    summarize_splits,
    verify_tss_splits,
)
from src.models.abmil import GatedABMIL
from src.train import resolve_device, train_and_evaluate


EXPERIMENTS: List[Dict[str, str]] = [
    {"name": "clinical_only", "label": "Clinical Only (MLP)", "arch": "tabular_only", "feature_mode": "clinical"},
    {"name": "rna_only", "label": "RNA-seq Only (MLP)", "arch": "tabular_only", "feature_mode": "rna"},
    {"name": "clinical_rna_only", "label": "Clinical + RNA (MLP)", "arch": "tabular_only", "feature_mode": "clinical_rna"},
    {"name": "wsi_only", "label": "WSI Only (Gated ABMIL)", "arch": "wsi_only", "feature_mode": "none"},
    {"name": "mm_wsi_clinical_gated", "label": "WSI + Clinical (Gated)", "arch": "multimodal_gated", "feature_mode": "clinical"},
    {"name": "mm_wsi_clin_rna_concat", "label": "WSI + Clin + RNA (Concat)", "arch": "multimodal_concat", "feature_mode": "clinical_rna"},
    {"name": "mm_wsi_clin_rna_gated", "label": "WSI + Clin + RNA (Gated)", "arch": "multimodal_gated", "feature_mode": "clinical_rna"},
]


def preload_wsi_cache(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Preload float16 tile embedding matrices once to avoid repeated HDF5 reads."""
    unique_paths = sorted(df["embedding_path"].unique().tolist())
    cache: Dict[str, np.ndarray] = {}
    for p_str in tqdm(unique_paths, desc="Preloading UNI2-h .h5 embeddings", unit="slide"):
        feats, _ = load_slide_embeddings(Path(p_str), return_coords=False)
        if feats.ndim == 1:
            feats = feats[None, :]
        cache[p_str] = feats
    total_mb = sum(arr.nbytes for arr in cache.values()) / (1024 ** 2)
    print(f"Preloaded {len(cache)} slides in float16 ({total_mb:.1f} MB RAM).")
    return cache


@torch.no_grad()
def extract_attention_examples(
    wsi_state_dict: Dict[str, torch.Tensor],
    splits_df: pd.DataFrame,
    test_patient_df: pd.DataFrame,
    cfg: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save tile coordinates and ABMIL attention weights for representative unseen test slides."""
    device = resolve_device(cfg["training"].get("device", "auto"))
    model = GatedABMIL(
        input_dim=int(cfg["model"]["embedding_dim"]),
        hidden_dim=int(cfg["model"]["abmil_hidden_dim"]),
        attention_dim=int(cfg["model"]["abmil_attention_dim"]),
        num_classes=int(cfg["data"]["num_classes"]),
        dropout=float(cfg["model"]["abmil_dropout"]),
    ).to(device)
    model.load_state_dict(wsi_state_dict)
    model.eval()

    test_slides = splits_df[splits_df["split"] == "test"].copy()
    merged = test_slides.merge(
        test_patient_df[["patient_id", "prob_cal_0", "prob_cal_1", "prob_cal_2"]],
        on="patient_id",
        how="inner",
    )

    examples: List[Dict[str, Any]] = []
    # Pick 1 confident correct slide per WHO class + 1 ambiguous/low-confidence slide
    for cls_idx in range(int(cfg["data"]["num_classes"])):
        sub = merged[merged["label"] == cls_idx].copy()
        if sub.empty:
            continue
        sub["pred_prob_true"] = sub[f"prob_cal_{cls_idx}"]
        # Prefer slides with moderate-to-high tile count for visually rich spatial maps
        sub = sub.sort_values("pred_prob_true", ascending=False)
        chosen = sub.iloc[0]
        examples.append({"role": f"class_{cls_idx}_confident", "row": chosen})

    # Pick most ambiguous test slide (lowest max calibrated probability)
    merged["max_prob"] = merged[["prob_cal_0", "prob_cal_1", "prob_cal_2"]].max(axis=1)
    ambiguous = merged.sort_values("max_prob", ascending=True).iloc[0]
    examples.append({"role": "ambiguous_low_conf", "row": ambiguous})

    payload: Dict[str, Any] = {}
    meta_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(examples):
        row = item["row"]
        feats, coords = load_slide_embeddings(Path(row["embedding_path"]), return_coords=True)
        tiles_t = torch.from_numpy(feats.astype(np.float32)).unsqueeze(0).to(device)
        out = model(tiles_t)
        attn = out.attention_weights.squeeze(0).cpu().numpy()
        probs = torch.softmax(out.logits.squeeze(0), dim=-1).cpu().numpy()

        key = f"ex{idx}"
        payload[f"{key}_attn"] = attn.astype(np.float32)
        if coords is not None:
            payload[f"{key}_coords"] = coords.astype(np.int64)
        meta_records.append(
            {
                "key": key,
                "role": item["role"],
                "slide_id": str(row["slide_id"]),
                "patient_id": str(row["patient_id"]),
                "tss_code": str(row["tss_code"]),
                "true_label": int(row["label"]),
                "n_tiles": int(len(attn)),
                "has_coords": coords is not None,
                "prob_0": float(row["prob_cal_0"]),
                "prob_1": float(row["prob_cal_1"]),
                "prob_2": float(row["prob_cal_2"]),
                "slide_raw_probs": probs.tolist(),
                "attn_entropy": float(
                    -np.sum(np.clip(attn, 1e-12, 1.0) * np.log(np.clip(attn, 1e-12, 1.0)))
                    / max(np.log(len(attn)), 1e-8)
                ),
            }
        )

    np.savez_compressed(out_path, **payload)
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta_records, f, indent=2)
    print(f"Saved {len(meta_records)} spatial attention examples to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run glioma multimodal MIL benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "default.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override list of random seeds.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds: List[int] = args.seeds if args.seeds is not None else [int(s) for s in cfg["seeds"]]
    device = resolve_device(cfg["training"].get("device", "auto"))
    print(f"Running benchmark on device: {device} | seeds={seeds}")

    meta_path = REPO_ROOT / cfg["data"]["metadata_csv"]
    rna_path = REPO_ROOT / cfg["data"]["rna_parquet"]
    split_path = REPO_ROOT / cfg["splits"]["split_file"]
    results_dir = REPO_ROOT / cfg["evaluation"]["results_dir"]
    preds_dir = results_dir / "predictions"
    results_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(meta_path)
    # Normalize embedding paths relative to REPO_ROOT
    meta_df["embedding_path"] = meta_df["embedding_path"].map(
        lambda p: str((REPO_ROOT / p).resolve()) if not Path(p).is_absolute() else p
    )

    rna_df: Optional[pd.DataFrame] = None
    if rna_path.exists():
        rna_df = pd.read_csv(rna_path, index_col=0)
        print(f"Loaded RNA-seq matrix: {rna_df.shape[0]} patients x {rna_df.shape[1]} genes")
    else:
        print("WARNING: RNA-seq matrix not found; RNA experiments will be skipped.")

    # Deterministic hospital-level TSS splits
    splits_df = create_tss_splits(
        meta_df,
        patient_col="patient_id",
        tss_col="tss_code",
        label_col="label",
        train_ratio=float(cfg["splits"]["train_ratio"]),
        val_ratio=float(cfg["splits"]["val_ratio"]),
        test_ratio=float(cfg["splits"]["test_ratio"]),
        seed=int(cfg["splits"]["split_seed"]),
    )
    verify_tss_splits(splits_df)
    splits_df.to_csv(split_path, index=False)

    summaries = summarize_splits(splits_df)
    print("\n=== Strict Hospital-Level (TSS) Split Summary ===")
    print(format_split_table(summaries, cfg["data"]["class_names"]))
    split_meta = [
        {
            "split": s.split,
            "n_hospitals": s.n_hospitals,
            "n_patients": s.n_patients,
            "n_slides": s.n_slides,
            "class_counts": s.class_counts,
            "tss_codes": s.tss_codes,
        }
        for s in summaries
    ]
    with open(results_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    # Preload WSI embeddings once
    wsi_cache = preload_wsi_cache(splits_df)

    # Filter out RNA experiments if rna_df is unavailable
    active_exps = [
        e for e in EXPERIMENTS if not ("rna" in e["feature_mode"] and rna_df is None)
    ]

    per_seed_rows: List[Dict[str, Any]] = []
    conformal_rows: List[Dict[str, Any]] = []
    saved_wsi_state: Optional[Dict[str, torch.Tensor]] = None
    saved_wsi_test_df: Optional[pd.DataFrame] = None

    t0 = time.time()
    for exp in active_exps:
        exp_name = exp["name"]
        print(f"\n--- Experiment: {exp['label']} ({exp_name}) ---")
        for s_idx, seed in enumerate(seeds):
            need_state = (exp_name == "wsi_only" and s_idx == 0)
            res = train_and_evaluate(
                experiment_name=exp_name,
                arch=exp["arch"],
                feature_mode=exp["feature_mode"],
                splits_df=splits_df,
                rna_df=rna_df,
                cfg=cfg,
                seed=seed,
                save_state_dict=need_state,
                wsi_cache=wsi_cache,
            )

            # Persist per-patient predictions on val and unseen test hospitals
            res.test_patient_df.to_csv(
                preds_dir / f"{exp_name}_seed{seed}_test.csv", index=False
            )
            res.val_patient_df.to_csv(
                preds_dir / f"{exp_name}_seed{seed}_val.csv", index=False
            )

            if need_state and res.model_state_dict is not None:
                saved_wsi_state = res.model_state_dict
                saved_wsi_test_df = res.test_patient_df.copy()

            row: Dict[str, Any] = {
                "experiment": exp_name,
                "label": exp["label"],
                "seed": seed,
                "best_epoch": res.best_epoch,
                "best_val_auroc": res.best_val_auroc,
                "temperature": res.temperature,
                "mean_wsi_gate": res.mean_wsi_gate if res.mean_wsi_gate is not None else np.nan,
            }
            for k, v in res.metrics_raw.items():
                row[f"raw_{k}"] = v
            for k, v in res.metrics_cal.items():
                row[f"cal_{k}"] = v
            row["raw_aurc"] = res.risk_coverage_raw["aurc"]
            row["raw_augrc"] = res.risk_coverage_raw["augrc"]
            row["cal_aurc"] = res.risk_coverage_cal["aurc"]
            row["cal_e_aurc"] = res.risk_coverage_cal["e_aurc"]
            row["cal_augrc"] = res.risk_coverage_cal["augrc"]
            for cov_k, acc_v in res.risk_coverage_cal["acc_at_coverage"].items():
                row[f"cal_acc@{cov_k}"] = acc_v
            per_seed_rows.append(row)

            for c_list in (res.conformal_lac, res.conformal_aps):
                for entry in c_list:
                    conformal_rows.append(
                        {"experiment": exp_name, "label": exp["label"], "seed": seed, **entry}
                    )

            print(
                f"  seed={seed:4d} | ep={res.best_epoch:2d} | "
                f"3c-AUROC={res.metrics_cal['macro_auroc']:.4f} | "
                f"BalAcc={res.metrics_cal['balanced_accuracy']:.4f} | "
                f"IDH-AUROC={res.metrics_cal.get('idh_auroc', float('nan')):.4f} | "
                f"ECE {res.metrics_raw['ece']:.4f}->{res.metrics_cal['ece']:.4f} (T={res.temperature:.2f}) | "
                f"AUGRC={res.risk_coverage_cal['augrc']:.4f}",
                flush=True,
            )

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(results_dir / "per_seed_metrics.csv", index=False)

    conformal_df = pd.DataFrame(conformal_rows)
    conformal_df.to_csv(results_dir / "conformal_per_seed.csv", index=False)

    # Aggregate mean and std across seeds
    metric_cols = [
        c for c in per_seed_df.columns if c not in {"experiment", "label", "seed"}
    ]
    agg_rows: List[Dict[str, Any]] = []
    for exp in active_exps:
        sub = per_seed_df[per_seed_df["experiment"] == exp["name"]]
        rec: Dict[str, Any] = {"experiment": exp["name"], "label": exp["label"], "n_seeds": len(sub)}
        for col in metric_cols:
            rec[f"{col}_mean"] = float(sub[col].mean())
            rec[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        agg_rows.append(rec)
    summary_df = pd.DataFrame(agg_rows)
    summary_df.to_csv(results_dir / "benchmark_summary.csv", index=False)

    # Aggregate conformal prediction results across seeds
    conf_agg = (
        conformal_df.groupby(["experiment", "label", "method", "alpha", "target_coverage"], sort=False)[
            ["empirical_coverage", "avg_set_size", "singleton_rate", "abstention_rate", "singleton_accuracy", "empty_set_rate"]
        ]
        .agg(["mean", "std"])
    )
    conf_agg.columns = [f"{a}_{b}" for a, b in conf_agg.columns]
    conf_agg.reset_index().to_csv(results_dir / "conformal_summary.csv", index=False)

    if saved_wsi_state is not None and saved_wsi_test_df is not None:
        extract_attention_examples(
            saved_wsi_state,
            splits_df,
            saved_wsi_test_df,
            cfg,
            results_dir / "attention_examples.npz",
        )

    elapsed = time.time() - t0
    print(f"\n=== Benchmark Complete in {elapsed:.1f}s ===")
    display_cols = [
        "label",
        "cal_macro_auroc_mean",
        "cal_balanced_accuracy_mean",
        "cal_idh_auroc_mean",
        "raw_ece_mean",
        "cal_ece_mean",
        "cal_brier_mean",
        "cal_augrc_mean",
    ]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
