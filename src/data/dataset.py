"""PyTorch MIL Dataset, padded bag collate, and leak-free tabular/RNA preprocessing.

Loads pre-extracted foundation model tile embeddings (``.h5`` or ``.pt``) paired
with clinical covariates and optional compact RNA-seq features. All imputers,
encoders, scalers, and top-K RNA gene selectors are fit strictly on training
hospitals (``split == "train"``) to prevent inter-hospital data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset


@dataclass
class TabularPreprocessorState:
    """Fitted preprocessing state (fit strictly on training hospitals)."""

    feature_mode: str
    clinical_num_cols: List[str]
    clinical_cat_cols: List[str]
    selected_rna_genes: List[str]
    num_imputer: Optional[SimpleImputer]
    num_scaler: Optional[StandardScaler]
    cat_encoder: Optional[OneHotEncoder]
    rna_imputer: Optional[SimpleImputer]
    rna_scaler: Optional[StandardScaler]
    feature_names: List[str]

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)


def fit_tabular_preprocessor(
    train_df: pd.DataFrame,
    rna_df: Optional[pd.DataFrame],
    feature_mode: str,
    clinical_num_cols: Sequence[str],
    clinical_cat_cols: Sequence[str],
    rna_top_k: int = 128,
) -> TabularPreprocessorState:
    """Fit clinical and/or RNA-seq preprocessors strictly on training patients."""
    if feature_mode not in {"none", "clinical", "rna", "clinical_rna"}:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    # Deduplicate to patient level so multi-slide patients do not skew scaler statistics
    pat_df = train_df.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)

    num_cols = [c for c in clinical_num_cols if c in pat_df.columns]
    cat_cols = [c for c in clinical_cat_cols if c in pat_df.columns]

    num_imputer = num_scaler = cat_encoder = None
    rna_imputer = rna_scaler = None
    selected_genes: List[str] = []
    feature_names: List[str] = []

    if feature_mode in {"clinical", "clinical_rna"}:
        if num_cols:
            num_vals = pat_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            # Keep only columns that have at least one non-NaN value in train
            valid_mask = ~np.all(np.isnan(num_vals), axis=0)
            num_cols = [c for c, ok in zip(num_cols, valid_mask) if ok]
            if num_cols:
                num_vals = num_vals[:, valid_mask]
                num_imputer = SimpleImputer(strategy="median")
                num_scaler = StandardScaler()
                imp = num_imputer.fit_transform(num_vals)
                num_scaler.fit(imp)
                feature_names.extend([f"clin_num:{c}" for c in num_cols])

        if cat_cols:
            cat_vals = pat_df[cat_cols].fillna("Unknown").astype(str)
            cat_encoder = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype=np.float32
            )
            cat_encoder.fit(cat_vals)
            for col, cats in zip(cat_cols, cat_encoder.categories_):
                feature_names.extend([f"clin_cat:{col}={v}" for v in cats])

    if feature_mode in {"rna", "clinical_rna"}:
        if rna_df is None or rna_df.empty:
            raise ValueError(f"feature_mode={feature_mode!r} requires a non-empty rna_df.")
        train_pids = [p for p in pat_df["patient_id"] if p in rna_df.index]
        if not train_pids:
            raise ValueError("No training patients found in rna_df index.")
        sub_rna = rna_df.loc[train_pids].apply(pd.to_numeric, errors="coerce")
        # Drop genes with >30% missing in train, then pick top-K variance strictly on train
        miss_frac = sub_rna.isna().mean(axis=0)
        keep_genes = miss_frac[miss_frac <= 0.30].index.tolist()
        sub_rna = sub_rna[keep_genes]
        variances = sub_rna.var(axis=0, skipna=True).fillna(0.0)
        k = min(rna_top_k, len(variances))
        selected_genes = variances.sort_values(ascending=False).index[:k].tolist()

        rna_vals = sub_rna[selected_genes].to_numpy(dtype=np.float64)
        rna_imputer = SimpleImputer(strategy="median")
        rna_scaler = StandardScaler()
        rna_imp = rna_imputer.fit_transform(rna_vals)
        rna_scaler.fit(rna_imp)
        feature_names.extend([f"rna:{g}" for g in selected_genes])

    return TabularPreprocessorState(
        feature_mode=feature_mode,
        clinical_num_cols=num_cols,
        clinical_cat_cols=cat_cols,
        selected_rna_genes=selected_genes,
        num_imputer=num_imputer,
        num_scaler=num_scaler,
        cat_encoder=cat_encoder,
        rna_imputer=rna_imputer,
        rna_scaler=rna_scaler,
        feature_names=feature_names,
    )


def transform_tabular_features(
    df: pd.DataFrame,
    rna_df: Optional[pd.DataFrame],
    state: TabularPreprocessorState,
) -> np.ndarray:
    """Transform clinical and/or RNA-seq features using a train-fitted preprocessor."""
    n = len(df)
    if state.feature_mode == "none":
        return np.zeros((n, 1), dtype=np.float32)

    blocks: List[np.ndarray] = []

    if state.feature_mode in {"clinical", "clinical_rna"}:
        if state.clinical_num_cols and state.num_imputer is not None and state.num_scaler is not None:
            num_vals = (
                df[state.clinical_num_cols]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float64)
            )
            num_scaled = state.num_scaler.transform(state.num_imputer.transform(num_vals))
            blocks.append(num_scaled.astype(np.float32))

        if state.clinical_cat_cols and state.cat_encoder is not None:
            cat_vals = df[state.clinical_cat_cols].fillna("Unknown").astype(str)
            cat_oh = state.cat_encoder.transform(cat_vals).astype(np.float32)
            blocks.append(cat_oh)

    if state.feature_mode in {"rna", "clinical_rna"}:
        assert rna_df is not None and state.rna_imputer is not None and state.rna_scaler is not None
        sub = rna_df.reindex(df["patient_id"].values)[state.selected_rna_genes]
        rna_vals = sub.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        rna_scaled = state.rna_scaler.transform(state.rna_imputer.transform(rna_vals))
        blocks.append(rna_scaled.astype(np.float32))

    if not blocks:
        return np.zeros((n, 1), dtype=np.float32)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def load_slide_embeddings(
    path: Path, return_coords: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load tile embeddings (and optional spatial coordinates) from ``.h5`` or ``.pt``."""
    suffix = path.suffix.lower()
    if suffix == ".h5":
        with h5py.File(path, "r") as f:
            feat_key = None
            for cand in ("features", "embeddings", "feats", "x"):
                if cand in f:
                    feat_key = cand
                    break
            if feat_key is None:
                # Fallback to first 2D floating dataset
                for k in f.keys():
                    if isinstance(f[k], h5py.Dataset) and f[k].ndim == 2:
                        feat_key = k
                        break
            if feat_key is None:
                raise KeyError(f"Could not locate feature dataset in {path}: keys={list(f.keys())}")
            feats = np.asarray(f[feat_key][:], dtype=np.float16)
            coords = None
            if return_coords and "coords" in f:
                coords = np.asarray(f["coords"][:], dtype=np.int64)
        return feats, coords

    if suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            feats = obj["features"].numpy().astype(np.float16)
            coords = obj["coords"].numpy() if (return_coords and "coords" in obj) else None
            return feats, coords
        return obj.numpy().astype(np.float16), None

    raise ValueError(f"Unsupported embedding file format: {path}")


class GliomaMILDataset(Dataset):
    """PyTorch Dataset pairing WSI tile bags with preprocessed clinical/omic vectors."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        tabular_features: np.ndarray,
        max_tiles: Optional[int] = None,
        is_train: bool = False,
        load_wsi: bool = True,
        cache_in_memory: bool = True,
        embedding_dim: int = 1536,
    ) -> None:
        self.df = metadata_df.reset_index(drop=True)
        self.tabular = np.asarray(tabular_features, dtype=np.float32)
        self.max_tiles = max_tiles
        self.is_train = is_train
        self.load_wsi = load_wsi
        self.cache_in_memory = cache_in_memory
        self.embedding_dim = embedding_dim
        self._cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _get_tiles(self, idx: int) -> np.ndarray:
        if idx in self._cache:
            return self._cache[idx]
        path = Path(self.df.loc[idx, "embedding_path"])
        feats, _ = load_slide_embeddings(path, return_coords=False)
        if feats.ndim == 1:
            feats = feats[None, :]
        if self.cache_in_memory:
            self._cache[idx] = feats
        return feats

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        if self.load_wsi:
            feats = self._get_tiles(idx)
            n_tiles = feats.shape[0]
            if self.max_tiles is not None and n_tiles > self.max_tiles:
                if self.is_train:
                    sel = torch.randperm(n_tiles)[: self.max_tiles].numpy()
                else:
                    sel = np.linspace(0, n_tiles - 1, num=self.max_tiles, dtype=np.int64)
                feats = feats[sel]
            tile_tensor = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float16))
        else:
            tile_tensor = torch.zeros((1, 1), dtype=torch.float16)

        return {
            "tile_embeddings": tile_tensor,
            "tabular": torch.from_numpy(self.tabular[idx]),
            "label": int(row["label"]),
            "slide_id": str(row["slide_id"]),
            "patient_id": str(row["patient_id"]),
            "tss_code": str(row["tss_code"]),
        }


def mil_collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Pad variable-length tile bags in a batch and build boolean attention masks."""
    batch_size = len(batch)
    lengths = [int(item["tile_embeddings"].shape[0]) for item in batch]  # type: ignore[union-attr]
    max_len = max(lengths)
    feat_dim = int(batch[0]["tile_embeddings"].shape[1])  # type: ignore[union-attr]

    padded = torch.zeros((batch_size, max_len, feat_dim), dtype=batch[0]["tile_embeddings"].dtype)  # type: ignore[union-attr]
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, item in enumerate(batch):
        tiles: torch.Tensor = item["tile_embeddings"]  # type: ignore[assignment]
        n = tiles.shape[0]
        padded[i, :n] = tiles
        mask[i, :n] = True

    tabular = torch.stack([item["tabular"] for item in batch], dim=0)  # type: ignore[arg-type]
    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)

    return {
        "tile_embeddings": padded,
        "mask": mask,
        "tabular": tabular,
        "labels": labels,
        "slide_ids": [str(item["slide_id"]) for item in batch],
        "patient_ids": [str(item["patient_id"]) for item in batch],
        "tss_codes": [str(item["tss_code"]) for item in batch],
    }
