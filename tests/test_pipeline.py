"""Unit tests verifying zero-leakage TSS splits, MIL attention masking, calibration, and conformal prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import mil_collate_fn
from src.data.splits import create_tss_splits, verify_tss_splits
from src.evaluation.calibration import (
    TemperatureScaler,
    compute_classification_and_calibration_metrics,
    softmax_np,
)
from src.evaluation.selective import compute_risk_coverage, evaluate_split_conformal
from src.models.abmil import GatedABMIL
from src.models.multimodal import GatedMultimodalClassifier, TabularClassifier


def test_tss_splits_zero_leakage() -> None:
    rng = np.random.default_rng(0)
    rows = []
    tss_list = [f"{i:02d}" for i in range(1, 25)]
    for idx in range(180):
        tss = tss_list[idx % len(tss_list)]
        pid = f"TCGA-{tss}-{1000 + idx:04d}"
        lbl = int(rng.integers(0, 3))
        rows.append({"slide_id": f"{pid}-01Z-00-DX1", "patient_id": pid, "tss_code": tss, "label": lbl})
    df = pd.DataFrame(rows)
    out1 = create_tss_splits(df, seed=42)
    out2 = create_tss_splits(df, seed=42)
    verify_tss_splits(out1)
    assert out1["split"].tolist() == out2["split"].tolist(), "TSS split must be deterministic"
    print("[PASS] test_tss_splits_zero_leakage")


def test_abmil_and_multimodal_masking() -> None:
    torch.manual_seed(0)
    batch = [
        {"tile_embeddings": torch.randn(5, 16), "tabular": torch.randn(8), "label": 0, "slide_id": "s1", "patient_id": "p1", "tss_code": "01"},
        {"tile_embeddings": torch.randn(12, 16), "tabular": torch.randn(8), "label": 1, "slide_id": "s2", "patient_id": "p2", "tss_code": "02"},
    ]
    collated = mil_collate_fn(batch)
    tiles, mask, tab = collated["tile_embeddings"], collated["mask"], collated["tabular"]
    assert tiles.shape == (2, 12, 16)
    assert mask.shape == (2, 12)
    assert mask[0, 5:].sum().item() == 0

    abmil = GatedABMIL(input_dim=16, hidden_dim=32, attention_dim=16, num_classes=3, dropout=0.0)
    abmil.eval()
    out = abmil(tiles, mask=mask)
    assert out.logits.shape == (2, 3)
    assert torch.allclose(out.attention_weights.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(out.attention_weights[0, 5:], torch.zeros(7), atol=1e-6)

    for fusion_type in ("gated", "concat"):
        mm = GatedMultimodalClassifier(
            wsi_input_dim=16,
            tabular_input_dim=8,
            abmil_hidden_dim=32,
            abmil_attention_dim=16,
            tabular_hidden_dim=16,
            tabular_out_dim=16,
            fusion_dim=24,
            num_classes=3,
            dropout=0.0,
            fusion_type=fusion_type,
        )
        mm.eval()
        mout = mm(tiles, mask=mask, tabular=tab)
        assert mout.logits.shape == (2, 3)
        if fusion_type == "gated":
            assert mout.gate_values is not None and mout.gate_values.shape == (2, 24)

    tab_clf = TabularClassifier(input_dim=8, hidden_dim=16, out_dim=16, num_classes=3)
    tout = tab_clf(tabular=tab)
    assert tout.logits.shape == (2, 3)
    print("[PASS] test_abmil_and_multimodal_masking")


def test_calibration_and_selective() -> None:
    rng = np.random.default_rng(7)
    n = 400
    labels = rng.integers(0, 3, size=n)
    # Overconfident logits (scale 5.0)
    logits = rng.normal(0, 1.5, size=(n, 3))
    logits[np.arange(n), labels] += 2.5
    logits *= 3.0

    val_l, val_y = logits[:200], labels[:200]
    test_l, test_y = logits[200:], labels[200:]

    raw_p = softmax_np(test_l)
    ts = TemperatureScaler()
    temp = ts.fit(val_l, val_y)
    cal_p = ts.transform_probs(test_l)
    val_cal_p = ts.transform_probs(val_l)

    assert temp > 1.0, f"Expected T > 1 for overconfident logits, got {temp}"
    assert np.array_equal(np.argmax(raw_p, axis=1), np.argmax(cal_p, axis=1))

    m_raw = compute_classification_and_calibration_metrics(raw_p, test_y)
    m_cal = compute_classification_and_calibration_metrics(cal_p, test_y)
    assert m_cal["nll"] < m_raw["nll"], "Temperature scaling should lower test NLL on overconfident logits"
    assert "idh_auroc" in m_cal

    rc = compute_risk_coverage(cal_p, test_y)
    assert 0.0 <= rc.augrc <= rc.aurc <= 1.0

    for method in ("lac", "aps"):
        conf = evaluate_split_conformal(val_cal_p, val_y, cal_p, test_y, alphas=[0.10], method=method)
        assert len(conf) == 1
        assert conf[0]["empirical_coverage"] >= 0.80
    print("[PASS] test_calibration_and_selective")


if __name__ == "__main__":
    test_tss_splits_zero_leakage()
    test_abmil_and_multimodal_masking()
    test_calibration_and_selective()
    print("All pipeline tests passed!")
