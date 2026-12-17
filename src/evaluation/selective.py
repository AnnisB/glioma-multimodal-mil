"""Selective prediction (Risk-Coverage, AURC, AUGRC) and Split Conformal Prediction.

Implements:
1. Selective classification analysis using calibrated confidence scores:
   - Risk-Coverage curve ``R(c)``
   - Area Under Risk-Coverage curve (AURC) and Excess-AURC (E-AURC)
   - Area Under Generalized Risk-Coverage curve (AUGRC, Traub et al. / Jaeger Lab DKFZ)
   - Selective error / accuracy at fixed clinical coverage operating points (e.g. 80%, 60%)
2. Distribution-free Split Conformal Prediction (LAC and Adaptive Prediction Sets / APS)
   calibrated strictly on validation hospitals and evaluated on unseen test hospitals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class RiskCoverageResult:
    """Outputs of a selective prediction Risk-Coverage analysis."""

    coverages: np.ndarray
    risks: np.ndarray
    generalized_risks: np.ndarray
    aurc: float
    e_aurc: float
    augrc: float
    risk_at_coverage: Dict[str, float]
    acc_at_coverage: Dict[str, float]


def predictive_confidence(probs: np.ndarray, method: str = "msp") -> np.ndarray:
    """Compute per-sample confidence score from predicted class probabilities."""
    if method == "msp":
        return np.max(probs, axis=1)
    if method == "neg_entropy":
        p = np.clip(probs, 1e-12, 1.0)
        ent = -np.sum(p * np.log(p), axis=1)
        return -ent
    if method == "margin":
        part = np.sort(probs, axis=1)
        return part[:, -1] - part[:, -2]
    raise ValueError(f"Unknown confidence method: {method}")


def compute_risk_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    confidence_method: str = "msp",
    operating_coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.5),
) -> RiskCoverageResult:
    """Compute Risk-Coverage curve, AURC, E-AURC, and AUGRC."""
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(probs, axis=1)
    errors = (preds != labels).astype(np.float64)
    conf = predictive_confidence(probs, method=confidence_method)

    # Sort descending by confidence (most confident slides retained first)
    order = np.argsort(-conf, kind="mergesort")
    sorted_errors = errors[order]
    n = len(labels)

    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / n
    cum_errors = np.cumsum(sorted_errors)
    risks = cum_errors / ks  # Conditional selective risk R(c)
    generalized_risks = cum_errors / n  # Unnormalized risk c * R(c)

    # Discrete trapezoid integration on [1/n, 1] anchored at (0, 0) for AUGRC
    aurc = float(np.mean(risks))
    augrc = float(
        np.trapezoid(
            np.concatenate([[0.0], generalized_risks]),
            np.concatenate([[0.0], coverages]),
        )
    )

    # Oracle AURC (all correct examples ranked before all errors)
    total_err = float(np.sum(errors))
    n_correct = int(n - total_err)
    oracle_errors = np.concatenate([np.zeros(n_correct), np.ones(n - n_correct)])
    oracle_risks = np.cumsum(oracle_errors) / ks
    oracle_aurc = float(np.mean(oracle_risks))
    e_aurc = float(max(0.0, aurc - oracle_aurc))

    risk_at_cov: Dict[str, float] = {}
    acc_at_cov: Dict[str, float] = {}
    for cov in operating_coverages:
        idx = max(0, min(n - 1, int(np.ceil(cov * n)) - 1))
        key = f"{int(round(cov * 100))}%"
        r = float(risks[idx])
        risk_at_cov[key] = r
        acc_at_cov[key] = float(1.0 - r)

    return RiskCoverageResult(
        coverages=coverages,
        risks=risks,
        generalized_risks=generalized_risks,
        aurc=aurc,
        e_aurc=e_aurc,
        augrc=augrc,
        risk_at_coverage=risk_at_cov,
        acc_at_coverage=acc_at_cov,
    )


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample Split Conformal quantile at level ceil((n+1)(1-alpha))/n."""
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def _aps_scores(probs: np.ndarray) -> np.ndarray:
    """Compute Adaptive Prediction Sets (APS) cumulative probability scores for all classes."""
    n, k = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cum_probs = np.cumsum(sorted_probs, axis=1)
    scores = np.empty_like(probs)
    row_idx = np.arange(n)[:, None]
    scores[row_idx, order] = cum_probs
    return scores


def evaluate_split_conformal(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    method: str = "lac",
) -> List[Dict[str, float]]:
    """Run Split Conformal Prediction calibrated on validation hospitals.

    Supports:
    - ``"lac"``: Least Ambiguous Classifier score ``s(x, y) = 1 - p_y(x)``.
    - ``"aps"``: Adaptive Prediction Sets (Romano et al., NeurIPS 2020).

    Returns a list of per-alpha summary dicts containing empirical coverage,
    average prediction set size, singleton coverage (abstention rate when
    abstaining on ``|C(x)| != 1``), and accuracy on singleton predictions.
    """
    val_labels = np.asarray(val_labels, dtype=np.int64)
    test_labels = np.asarray(test_labels, dtype=np.int64)

    if method == "lac":
        cal_scores = 1.0 - val_probs[np.arange(len(val_labels)), val_labels]
        test_all_scores = 1.0 - test_probs
    elif method == "aps":
        val_all = _aps_scores(val_probs)
        cal_scores = val_all[np.arange(len(val_labels)), val_labels]
        test_all_scores = _aps_scores(test_probs)
    else:
        raise ValueError(f"Unknown conformal method: {method}")

    results: List[Dict[str, float]] = []
    for alpha in alphas:
        q_hat = _conformal_quantile(cal_scores, alpha)
        pred_sets = test_all_scores <= q_hat  # [N_test, C] boolean

        # Guarantee non-empty sets only if desired? Standard LAC/APS can emit empty sets
        # at high alpha when confident threshold > max prob; track empty rate transparently.
        set_sizes = pred_sets.sum(axis=1)
        covered = pred_sets[np.arange(len(test_labels)), test_labels]

        singleton_mask = set_sizes == 1
        singleton_rate = float(np.mean(singleton_mask))
        if np.any(singleton_mask):
            singleton_preds = np.argmax(pred_sets[singleton_mask], axis=1)
            singleton_acc = float(
                np.mean(singleton_preds == test_labels[singleton_mask])
            )
        else:
            singleton_acc = float("nan")

        results.append(
            {
                "method": method,
                "alpha": float(alpha),
                "target_coverage": float(1.0 - alpha),
                "empirical_coverage": float(np.mean(covered)),
                "avg_set_size": float(np.mean(set_sizes)),
                "singleton_rate": singleton_rate,
                "abstention_rate": float(1.0 - singleton_rate),
                "singleton_accuracy": singleton_acc,
                "empty_set_rate": float(np.mean(set_sizes == 0)),
                "q_hat": float(q_hat),
            }
        )

    return results
