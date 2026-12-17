"""Post-hoc calibration (Temperature Scaling) and classification/calibration metrics.

Evaluates both the primary 3-class WHO CNS5 molecular subtyping task
(IDH-wt, IDH-mut non-codel, IDH-mut 1p/19q-codel) and the derived binary
IDH mutation status task (IDH-mut vs IDH-wt) under inter-hospital shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable NumPy softmax along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class TemperatureScaler(nn.Module):
    """Post-hoc Temperature Scaling (Guo et al., ICML 2017).

    Fits a single scalar temperature ``T > 0`` minimizing validation NLL on
    held-out validation hospitals without altering predicted class argmax.
    """

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(
            torch.tensor([float(np.log(init_temp))], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).clamp(0.05, 20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(0.05, 20.0)
        return logits / temp

    def fit(
        self, val_logits: np.ndarray, val_labels: np.ndarray, max_iter: int = 100
    ) -> float:
        """Fit temperature strictly on validation logits/labels via L-BFGS."""
        logits_t = torch.as_tensor(np.array(val_logits, copy=True), dtype=torch.float32)
        labels_t = torch.as_tensor(np.array(val_labels, copy=True), dtype=torch.long)

        optimizer = torch.optim.LBFGS(
            [self.log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature

    def transform_probs(self, logits: np.ndarray) -> np.ndarray:
        """Apply fitted temperature and return calibrated probabilities."""
        scaled = logits / self.temperature
        return softmax_np(scaled)


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean multiclass cross-entropy / NLL."""
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))


def multiclass_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score: mean squared error against one-hot targets."""
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float64)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """Compute top-label Expected Calibration Error (ECE), MCE, and bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    mce = 0.0
    n = len(labels)

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        bin_counts[b] = count
        if count > 0:
            acc = float(np.mean(accuracies[in_bin]))
            conf = float(np.mean(confidences[in_bin]))
            bin_acc[b] = acc
            bin_conf[b] = conf
            gap = abs(acc - conf)
            ece += (count / n) * gap
            mce = max(mce, gap)

    return float(ece), float(mce), {
        "bin_edges": bin_edges,
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_counts": bin_counts,
    }


def compute_classification_and_calibration_metrics(
    probs: np.ndarray, labels: np.ndarray, n_bins_ece: int = 15
) -> Dict[str, float]:
    """Compute 3-class WHO + derived binary IDH discrimination and calibration metrics."""
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(probs, axis=1)
    ece, mce, _ = expected_calibration_error(probs, labels, n_bins=n_bins_ece)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "ece": ece,
        "mce": mce,
        "brier": multiclass_brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
    }

    # 3-class Macro AUROC (One-vs-Rest)
    try:
        metrics["macro_auroc"] = float(
            roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["macro_auroc"] = float("nan")

    # Derived binary IDH mutation task:
    # Class 0 = IDH-wt, Classes {1, 2} = IDH-mutant
    if probs.shape[1] == 3:
        idh_true = (labels > 0).astype(np.int64)
        idh_prob = np.clip(probs[:, 1] + probs[:, 2], 0.0, 1.0)
        idh_pred = (idh_prob >= 0.5).astype(np.int64)
        idh_probs_2c = np.stack([1.0 - idh_prob, idh_prob], axis=1)
        idh_ece, _, _ = expected_calibration_error(idh_probs_2c, idh_true, n_bins=n_bins_ece)
        try:
            metrics["idh_auroc"] = float(roc_auc_score(idh_true, idh_prob))
            metrics["idh_auprc"] = float(average_precision_score(idh_true, idh_prob))
        except ValueError:
            metrics["idh_auroc"] = float("nan")
            metrics["idh_auprc"] = float("nan")
        metrics["idh_balanced_accuracy"] = float(
            balanced_accuracy_score(idh_true, idh_pred)
        )
        metrics["idh_brier"] = float(np.mean((idh_prob - idh_true) ** 2))
        metrics["idh_ece"] = idh_ece

    return metrics
