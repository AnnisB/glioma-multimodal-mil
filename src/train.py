"""Reproducible PyTorch training, patient-level aggregation, and evaluation loop.

Trains unimodal (WSI Gated-ABMIL, Clinical MLP, RNA-seq MLP, Clinical+RNA MLP)
and multimodal (Gated Multimodal Fusion / Concat Fusion) models with multi-seed
determinism, early stopping on unseen validation hospitals, post-hoc Temperature
Scaling, selective prediction (Risk-Coverage / AUGRC), and Split Conformal Prediction.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import (
    GliomaMILDataset,
    TabularPreprocessorState,
    fit_tabular_preprocessor,
    mil_collate_fn,
    transform_tabular_features,
)
from src.evaluation.calibration import (
    TemperatureScaler,
    compute_classification_and_calibration_metrics,
    softmax_np,
)
from src.evaluation.selective import (
    compute_risk_coverage,
    evaluate_split_conformal,
)
from src.models.abmil import GatedABMIL
from src.models.multimodal import GatedMultimodalClassifier, TabularClassifier


def set_seed(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


@dataclass
class RunResult:
    """Artifacts and metrics produced by one (model_name, seed) training run."""

    experiment_name: str
    seed: int
    best_epoch: int
    best_val_auroc: float
    temperature: float
    val_patient_df: pd.DataFrame
    test_patient_df: pd.DataFrame
    metrics_raw: Dict[str, float]
    metrics_cal: Dict[str, float]
    risk_coverage_raw: Dict[str, Any]
    risk_coverage_cal: Dict[str, Any]
    conformal_lac: List[Dict[str, float]]
    conformal_aps: List[Dict[str, float]]
    model_state_dict: Optional[Dict[str, torch.Tensor]] = None
    mean_wsi_gate: Optional[float] = None


def _build_model(
    arch: str,
    embedding_dim: int,
    tabular_dim: int,
    num_classes: int,
    model_cfg: Dict[str, Any],
) -> nn.Module:
    if arch == "wsi_only":
        return GatedABMIL(
            input_dim=embedding_dim,
            hidden_dim=int(model_cfg["abmil_hidden_dim"]),
            attention_dim=int(model_cfg["abmil_attention_dim"]),
            num_classes=num_classes,
            dropout=float(model_cfg["abmil_dropout"]),
        )
    if arch == "tabular_only":
        return TabularClassifier(
            input_dim=tabular_dim,
            hidden_dim=int(model_cfg["tabular_hidden_dim"]),
            out_dim=int(model_cfg["tabular_out_dim"]),
            num_classes=num_classes,
            dropout=float(model_cfg["tabular_dropout"]),
        )
    if arch in {"multimodal_gated", "multimodal_concat"}:
        fusion_type = "gated" if arch == "multimodal_gated" else "concat"
        return GatedMultimodalClassifier(
            wsi_input_dim=embedding_dim,
            tabular_input_dim=tabular_dim,
            abmil_hidden_dim=int(model_cfg["abmil_hidden_dim"]),
            abmil_attention_dim=int(model_cfg["abmil_attention_dim"]),
            tabular_hidden_dim=int(model_cfg["tabular_hidden_dim"]),
            tabular_out_dim=int(model_cfg["tabular_out_dim"]),
            fusion_dim=int(model_cfg["fusion_hidden_dim"]),
            num_classes=num_classes,
            dropout=float(model_cfg["fusion_dropout"]),
            fusion_type=fusion_type,
            modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.10)),
        )
    raise ValueError(f"Unknown architecture: {arch}")


def _forward_model(
    model: nn.Module,
    arch: str,
    tiles: torch.Tensor,
    mask: torch.Tensor,
    tabular: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if arch == "wsi_only":
        out = model(tiles, mask=mask)
        return out.logits, out.attention_weights, None
    out = model(tile_embeddings=tiles, mask=mask, tabular=tabular)
    return out.logits, out.attention_weights, out.gate_values


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    arch: str,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str], Optional[np.ndarray]]:
    """Run inference over a DataLoader and collect slide-level logits and metadata."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_slides: List[str] = []
    all_patients: List[str] = []
    all_tss: List[str] = []
    all_gates: List[np.ndarray] = []

    for batch in loader:
        tiles = batch["tile_embeddings"].to(device, dtype=torch.float32, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        tabular = batch["tabular"].to(device, non_blocking=True)
        logits, _, gate = _forward_model(model, arch, tiles, mask, tabular)

        all_logits.append(logits.cpu().numpy())
        all_labels.append(batch["labels"].numpy())
        all_slides.extend(batch["slide_ids"])
        all_patients.extend(batch["patient_ids"])
        all_tss.extend(batch["tss_codes"])
        if gate is not None:
            all_gates.append(gate.mean(dim=-1).cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    gates_np = np.concatenate(all_gates, axis=0) if all_gates else None
    return logits_np, labels_np, all_slides, all_patients, all_tss, gates_np


def aggregate_to_patient_level(
    logits: np.ndarray,
    labels: np.ndarray,
    slide_ids: List[str],
    patient_ids: List[str],
    tss_codes: List[str],
    gates: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Average slide logits per patient so multi-slide patients are evaluated once."""
    num_classes = logits.shape[1]
    data: Dict[str, Any] = {
        "slide_id": slide_ids,
        "patient_id": patient_ids,
        "tss_code": tss_codes,
        "label": labels.astype(int),
    }
    for c in range(num_classes):
        data[f"logit_{c}"] = logits[:, c]
    if gates is not None:
        data["wsi_gate"] = gates

    slide_df = pd.DataFrame(data)
    agg_dict: Dict[str, Any] = {
        "tss_code": "first",
        "label": "first",
        "slide_id": "count",
    }
    for c in range(num_classes):
        agg_dict[f"logit_{c}"] = "mean"
    if gates is not None:
        agg_dict["wsi_gate"] = "mean"

    pat_df = (
        slide_df.groupby("patient_id", sort=True)
        .agg(agg_dict)
        .rename(columns={"slide_id": "n_slides"})
        .reset_index()
    )
    return pat_df


def train_and_evaluate(
    experiment_name: str,
    arch: str,
    feature_mode: str,
    splits_df: pd.DataFrame,
    rna_df: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    seed: int = 42,
    save_state_dict: bool = False,
    wsi_cache: Optional[Dict[str, np.ndarray]] = None,
) -> RunResult:
    """Train one model configuration for one seed and run full test evaluation."""
    set_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    # Fit tabular/RNA preprocessor strictly on training hospitals
    prep_state: TabularPreprocessorState = fit_tabular_preprocessor(
        train_df=train_df,
        rna_df=rna_df,
        feature_mode=feature_mode,
        clinical_num_cols=cfg["data"]["clinical_num_cols"],
        clinical_cat_cols=cfg["data"]["clinical_cat_cols"],
        rna_top_k=int(cfg["data"].get("rna_top_k_genes", 128)),
    )
    x_train = transform_tabular_features(train_df, rna_df, prep_state)
    x_val = transform_tabular_features(val_df, rna_df, prep_state)
    x_test = transform_tabular_features(test_df, rna_df, prep_state)

    load_wsi = arch != "tabular_only"
    emb_dim = int(cfg["model"]["embedding_dim"])
    num_classes = int(cfg["data"]["num_classes"])

    train_ds = GliomaMILDataset(
        train_df,
        x_train,
        max_tiles=cfg["data"].get("max_tiles_train", 2048),
        is_train=True,
        load_wsi=load_wsi,
        cache_in_memory=(wsi_cache is None),
        embedding_dim=emb_dim,
    )
    val_ds = GliomaMILDataset(
        val_df,
        x_val,
        max_tiles=cfg["data"].get("max_tiles_eval", None),
        is_train=False,
        load_wsi=load_wsi,
        cache_in_memory=(wsi_cache is None),
        embedding_dim=emb_dim,
    )
    test_ds = GliomaMILDataset(
        test_df,
        x_test,
        max_tiles=cfg["data"].get("max_tiles_eval", None),
        is_train=False,
        load_wsi=load_wsi,
        cache_in_memory=(wsi_cache is None),
        embedding_dim=emb_dim,
    )

    # Share preloaded float16 tile cache across seeds/experiments to eliminate repeated disk I/O
    if load_wsi and wsi_cache is not None:
        for ds in (train_ds, val_ds, test_ds):
            for idx, p in enumerate(ds.df["embedding_path"].tolist()):
                if p in wsi_cache:
                    ds._cache[idx] = wsi_cache[p]

    batch_size = int(cfg["training"]["batch_size"])
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=mil_collate_fn,
        generator=gen,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=mil_collate_fn,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=mil_collate_fn,
        num_workers=0,
    )

    model = _build_model(
        arch=arch,
        embedding_dim=emb_dim,
        tabular_dim=max(1, prep_state.input_dim),
        num_classes=num_classes,
        model_cfg=cfg["model"],
    ).to(device)

    # Inverse-frequency class weights computed strictly on training slides
    if cfg["training"].get("class_weighted_loss", True):
        counts = np.bincount(train_df["label"].to_numpy(dtype=np.int64), minlength=num_classes)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"]["patience"])
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(cfg["training"]["lr"]) * 0.05
    )

    best_val_auroc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            tiles = batch["tile_embeddings"].to(device, dtype=torch.float32, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            tabular = batch["tabular"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = _forward_model(model, arch, tiles, mask, tabular)
            loss = criterion(logits, labels)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        # Patient-level validation on held-out validation hospitals
        v_logits, v_labels, v_sids, v_pids, v_tss, _ = predict_loader(
            model, arch, val_loader, device
        )
        v_pat = aggregate_to_patient_level(v_logits, v_labels, v_sids, v_pids, v_tss)
        v_pat_logits = v_pat[[f"logit_{c}" for c in range(num_classes)]].to_numpy()
        v_pat_probs = softmax_np(v_pat_logits)
        v_pat_y = v_pat["label"].to_numpy(dtype=np.int64)
        try:
            val_auroc = float(
                roc_auc_score(v_pat_y, v_pat_probs, multi_class="ovr", average="macro")
            )
        except ValueError:
            val_auroc = 0.0

        if val_auroc > best_val_auroc + 1e-4:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)

    # Final full-slide inference on validation and unseen test hospitals
    val_logits, val_labels, val_sids, val_pids, val_tss, val_gates = predict_loader(
        model, arch, val_loader, device
    )
    test_logits, test_labels, test_sids, test_pids, test_tss, test_gates = predict_loader(
        model, arch, test_loader, device
    )

    val_pat_df = aggregate_to_patient_level(
        val_logits, val_labels, val_sids, val_pids, val_tss, val_gates
    )
    test_pat_df = aggregate_to_patient_level(
        test_logits, test_labels, test_sids, test_pids, test_tss, test_gates
    )

    logit_cols = [f"logit_{c}" for c in range(num_classes)]
    val_pat_logits = val_pat_df[logit_cols].to_numpy(dtype=np.float64)
    val_pat_y = val_pat_df["label"].to_numpy(dtype=np.int64)
    test_pat_logits = test_pat_df[logit_cols].to_numpy(dtype=np.float64)
    test_pat_y = test_pat_df["label"].to_numpy(dtype=np.int64)

    # Raw (uncalibrated) probabilities
    val_probs_raw = softmax_np(val_pat_logits)
    test_probs_raw = softmax_np(test_pat_logits)

    # Post-hoc Temperature Scaling fit strictly on validation hospitals
    scaler = TemperatureScaler(init_temp=1.0)
    temp = scaler.fit(val_pat_logits, val_pat_y)
    val_probs_cal = scaler.transform_probs(val_pat_logits)
    test_probs_cal = scaler.transform_probs(test_pat_logits)

    for c in range(num_classes):
        val_pat_df[f"prob_raw_{c}"] = val_probs_raw[:, c]
        val_pat_df[f"prob_cal_{c}"] = val_probs_cal[:, c]
        test_pat_df[f"prob_raw_{c}"] = test_probs_raw[:, c]
        test_pat_df[f"prob_cal_{c}"] = test_probs_cal[:, c]

    n_bins = int(cfg["evaluation"].get("n_bins_ece", 15))
    metrics_raw = compute_classification_and_calibration_metrics(
        test_probs_raw, test_pat_y, n_bins_ece=n_bins
    )
    metrics_cal = compute_classification_and_calibration_metrics(
        test_probs_cal, test_pat_y, n_bins_ece=n_bins
    )

    rc_raw = compute_risk_coverage(test_probs_raw, test_pat_y, confidence_method="msp")
    rc_cal = compute_risk_coverage(test_probs_cal, test_pat_y, confidence_method="msp")

    alphas = cfg["evaluation"].get("conformal_alphas", [0.05, 0.10, 0.15, 0.20])
    conf_lac = evaluate_split_conformal(
        val_probs_cal, val_pat_y, test_probs_cal, test_pat_y, alphas=alphas, method="lac"
    )
    conf_aps = evaluate_split_conformal(
        val_probs_cal, val_pat_y, test_probs_cal, test_pat_y, alphas=alphas, method="aps"
    )

    mean_gate = (
        float(test_pat_df["wsi_gate"].mean())
        if "wsi_gate" in test_pat_df.columns
        else None
    )

    return RunResult(
        experiment_name=experiment_name,
        seed=seed,
        best_epoch=best_epoch,
        best_val_auroc=best_val_auroc,
        temperature=temp,
        val_patient_df=val_pat_df,
        test_patient_df=test_pat_df,
        metrics_raw=metrics_raw,
        metrics_cal=metrics_cal,
        risk_coverage_raw={
            "aurc": rc_raw.aurc,
            "e_aurc": rc_raw.e_aurc,
            "augrc": rc_raw.augrc,
            "risk_at_coverage": rc_raw.risk_at_coverage,
            "acc_at_coverage": rc_raw.acc_at_coverage,
        },
        risk_coverage_cal={
            "aurc": rc_cal.aurc,
            "e_aurc": rc_cal.e_aurc,
            "augrc": rc_cal.augrc,
            "risk_at_coverage": rc_cal.risk_at_coverage,
            "acc_at_coverage": rc_cal.acc_at_coverage,
        },
        conformal_lac=conf_lac,
        conformal_aps=conf_aps,
        model_state_dict=best_state if save_state_dict else None,
        mean_wsi_gate=mean_gate,
    )
