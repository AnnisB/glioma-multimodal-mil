"""Deterministic hospital-level (TCGA Tissue Source Site) splitting.

TCGA patient barcodes follow ``TCGA-XX-YYYY`` where ``XX`` identifies the
Tissue Source Site (contributing hospital / clinical center). Splitting strictly
by TSS guarantees zero patient overlap and zero hospital overlap between train,
validation, and test sets, measuring true out-of-distribution generalization
under scanner, staining, and clinical acquisition shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def extract_patient_id(barcode: str) -> str:
    """Return the 12-character TCGA patient barcode (TCGA-XX-YYYY)."""
    parts = str(barcode).strip().split("-")
    if len(parts) < 3 or parts[0] != "TCGA":
        raise ValueError(f"Invalid TCGA barcode: {barcode!r}")
    return "-".join(parts[:3])


def extract_tss_code(barcode: str) -> str:
    """Return the 2-character Tissue Source Site (hospital) code from a TCGA barcode."""
    parts = str(barcode).strip().split("-")
    if len(parts) < 2 or parts[0] != "TCGA":
        raise ValueError(f"Invalid TCGA barcode: {barcode!r}")
    return parts[1]


@dataclass(frozen=True)
class SplitSummary:
    """Summary statistics for a hospital-level split."""

    split: str
    n_hospitals: int
    n_patients: int
    n_slides: int
    class_counts: Dict[int, int]
    tss_codes: List[str]


def _score_assignment(
    split_counts: np.ndarray,
    target_totals: np.ndarray,
    global_class_probs: np.ndarray,
) -> float:
    """Objective measuring deviation from target split ratios and class balance.

    Args:
        split_counts: Array of shape ``[3, C]`` with patient counts per split & class.
        target_totals: Array of shape ``[3]`` with desired patient totals per split.
        global_class_probs: Array of shape ``[C]`` with overall class distribution.
    """
    totals = split_counts.sum(axis=1)
    # Heavy penalty if any split is empty or misses a class completely
    if np.any(totals == 0):
        return 1e9
    missing_classes = np.sum(split_counts == 0)

    size_err = np.sum(((totals - target_totals) / np.maximum(target_totals, 1.0)) ** 2)
    probs = split_counts / totals[:, None]
    class_err = np.sum((probs - global_class_probs[None, :]) ** 2)
    return float(2.0 * size_err + 4.0 * class_err + 10.0 * missing_classes)


def create_tss_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    tss_col: str = "tss_code",
    label_col: str = "label",
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
    n_restarts: int = 200,
) -> pd.DataFrame:
    """Deterministically assign hospitals (TSS codes) to train, val, and test splits.

    Each hospital is treated as an indivisible group so all slides and patients
    from a given hospital appear in exactly one split. A seeded randomized
    greedy search + local swap refinement finds a hospital partition that
    simultaneously matches the target split ratios and preserves class balance
    across unseen validation and test hospitals.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    work = df.copy()
    if patient_col not in work.columns:
        raise KeyError(f"Missing required column: {patient_col}")
    if tss_col not in work.columns:
        work[tss_col] = work[patient_col].map(extract_tss_code)

    # Deduplicate to patient level for balanced group partitioning
    patient_df = (
        work[[patient_col, tss_col, label_col]]
        .drop_duplicates(subset=[patient_col])
        .reset_index(drop=True)
    )
    classes = sorted(patient_df[label_col].unique().tolist())
    num_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    tss_groups = sorted(patient_df[tss_col].unique().tolist())
    n_groups = len(tss_groups)
    if n_groups < 3:
        raise ValueError(f"Need at least 3 distinct TSS hospitals, found {n_groups}")

    group_vecs = np.zeros((n_groups, num_classes), dtype=np.int64)
    for g_idx, tss in enumerate(tss_groups):
        sub = patient_df[patient_df[tss_col] == tss]
        for lbl in sub[label_col]:
            group_vecs[g_idx, class_to_idx[lbl]] += 1

    group_sizes = group_vecs.sum(axis=1)
    total_patients = int(group_sizes.sum())
    target_totals = np.array([train_ratio, val_ratio, test_ratio]) * total_patients
    global_class_probs = group_vecs.sum(axis=0) / max(total_patients, 1)

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_assign = np.zeros(n_groups, dtype=np.int64)

    # Deterministic largest-first order plus seeded jittered restarts
    base_order = np.argsort(-group_sizes, kind="mergesort")

    for restart in range(n_restarts):
        if restart == 0:
            order = base_order.copy()
        else:
            noisy_sizes = group_sizes * rng.uniform(0.7, 1.3, size=n_groups)
            order = np.argsort(-noisy_sizes, kind="mergesort")

        assign = np.full(n_groups, -1, dtype=np.int64)
        split_counts = np.zeros((3, num_classes), dtype=np.int64)

        for g_idx in order:
            vec = group_vecs[g_idx]
            cand_scores = []
            for s in range(3):
                split_counts[s] += vec
                # Soft objective during partial construction
                totals = split_counts.sum(axis=1)
                size_err = np.sum(
                    ((totals - target_totals) / np.maximum(target_totals, 1.0)) ** 2
                )
                class_err = 0.0
                for k in range(3):
                    if totals[k] > 0:
                        p = split_counts[k] / totals[k]
                        class_err += float(np.sum((p - global_class_probs) ** 2))
                cand_scores.append(2.0 * float(size_err) + 4.0 * class_err)
                split_counts[s] -= vec
            chosen = int(np.argmin(cand_scores))
            assign[g_idx] = chosen
            split_counts[chosen] += vec

        # Local 1-move refinement
        improved = True
        curr_score = _score_assignment(split_counts, target_totals, global_class_probs)
        while improved:
            improved = False
            for g_idx in range(n_groups):
                orig_s = int(assign[g_idx])
                vec = group_vecs[g_idx]
                for new_s in range(3):
                    if new_s == orig_s:
                        continue
                    split_counts[orig_s] -= vec
                    split_counts[new_s] += vec
                    trial = _score_assignment(
                        split_counts, target_totals, global_class_probs
                    )
                    if trial + 1e-9 < curr_score:
                        assign[g_idx] = new_s
                        curr_score = trial
                        improved = True
                        orig_s = new_s
                    else:
                        split_counts[new_s] -= vec
                        split_counts[orig_s] += vec

        if curr_score < best_score:
            best_score = curr_score
            best_assign = assign.copy()

    split_names = {0: "train", 1: "val", 2: "test"}
    tss_to_split = {tss: split_names[int(s)] for tss, s in zip(tss_groups, best_assign)}

    work["split"] = work[tss_col].map(tss_to_split)
    verify_tss_splits(work, patient_col=patient_col, tss_col=tss_col, label_col=label_col)
    return work


def verify_tss_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    tss_col: str = "tss_code",
    slide_col: str = "slide_id",
    label_col: str = "label",
) -> None:
    """Assert zero hospital, patient, or slide leakage across splits."""
    splits = ["train", "val", "test"]
    for s in splits:
        if s not in set(df["split"].unique()):
            raise AssertionError(f"Split {s!r} is missing from dataframe.")

    seen_tss: Dict[str, set] = {}
    seen_patients: Dict[str, set] = {}
    seen_slides: Dict[str, set] = {}
    all_classes = set(df[label_col].unique())

    for s in splits:
        sub = df[df["split"] == s]
        seen_tss[s] = set(sub[tss_col].unique())
        seen_patients[s] = set(sub[patient_col].unique())
        if slide_col in sub.columns:
            seen_slides[s] = set(sub[slide_col].unique())
        missing = all_classes - set(sub[label_col].unique())
        if missing:
            raise AssertionError(f"Split {s!r} is missing classes: {missing}")

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            tss_overlap = seen_tss[a] & seen_tss[b]
            pat_overlap = seen_patients[a] & seen_patients[b]
            if tss_overlap:
                raise AssertionError(
                    f"Hospital (TSS) leakage between {a} and {b}: {tss_overlap}"
                )
            if pat_overlap:
                raise AssertionError(
                    f"Patient leakage between {a} and {b}: {pat_overlap}"
                )
            if slide_col in df.columns:
                sld_overlap = seen_slides[a] & seen_slides[b]
                if sld_overlap:
                    raise AssertionError(
                        f"Slide leakage between {a} and {b}: {sld_overlap}"
                    )


def summarize_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    tss_col: str = "tss_code",
    label_col: str = "label",
) -> List[SplitSummary]:
    """Return structured per-split counts of hospitals, patients, slides, and classes."""
    summaries: List[SplitSummary] = []
    classes = sorted(df[label_col].unique().tolist())
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        pat_sub = sub.drop_duplicates(subset=[patient_col])
        counts = {int(c): int((pat_sub[label_col] == c).sum()) for c in classes}
        summaries.append(
            SplitSummary(
                split=split_name,
                n_hospitals=int(sub[tss_col].nunique()),
                n_patients=int(pat_sub.shape[0]),
                n_slides=int(sub.shape[0]),
                class_counts=counts,
                tss_codes=sorted(sub[tss_col].unique().tolist()),
            )
        )
    return summaries


def format_split_table(
    summaries: Iterable[SplitSummary], class_names: List[str]
) -> str:
    """Format split statistics as a readable Markdown table."""
    header = (
        "| Split | Hospitals (TSS) | Patients | Slides | "
        + " | ".join(class_names)
        + " |"
    )
    sep = "|---|---:|---:|---:|" + "|".join(["---:"] * len(class_names)) + "|"
    rows = [header, sep]
    for s in summaries:
        c_str = " | ".join(str(s.class_counts.get(i, 0)) for i in range(len(class_names)))
        rows.append(
            f"| {s.split} | {s.n_hospitals} | {s.n_patients} | {s.n_slides} | {c_str} |"
        )
    return "\n".join(rows)
