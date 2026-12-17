# Calibrated Multimodal Glioma Subtyping Under Inter-Hospital Shift

This project evaluates molecular subtyping of diffuse gliomas (TCGA-GBM and TCGA-LGG) from whole-slide pathology embeddings, clinical variables, and a compact RNA-seq panel under strict hospital-level splits.

The goal is to test two things on unseen clinical centers:
1. How well frozen pathology foundation-model embeddings (UNI2-h) and multimodal fusion generalize across hospitals.
2. Whether post-hoc calibration, selective abstention, and split conformal prediction reliably flag uncertain slides under domain shift.

## 1. Data and Validation Protocol

### Cohort
- Histopathology: pre-extracted UNI2-h tile embeddings (`[N, 1536]`, float16) with level-0 spatial coordinates `(x, y)` for primary FFPE diagnostic slides from [GarvS2007/UNI2H](https://huggingface.co/datasets/GarvS2007/UNI2H).
- Molecular labels: 3 WHO CNS5 diffuse glioma subtypes (`IDH-wt`, `IDH-mut non-codel`, `IDH-mut 1p/19q-codel`) from cBioPortal (`lgggbm_tcga_pub`, Ceccarelli et al., Cell 2016). Binary IDH status is also evaluated directly from the 3-class probabilities by summing `P(IDH-mut non-codel) + P(IDH-mut codel)`.
- Clinical covariates: age at diagnosis, sex, and Karnofsky Performance Score (KPS). Histological grade and histological diagnosis are excluded so the tabular branch does not rely on label shortcuts.
- Transcriptomics: `log2(RSEM + 1)` expression for 216 glioma and tumor-microenvironment genes queried from cBioPortal PanCancer Atlas (`gbm_tcga_pan_can_atlas_2018` and `lgg_tcga_pan_can_atlas_2018`), excluding `IDH1` and `IDH2`. Top-128 high-variance gene selection, median imputation, and standardization are fit on the training hospitals only.

Only patients with both WSI embeddings and RNA-seq available are kept (`n = 568` patients across `35` hospitals). Restricting to complete-modality patients avoids missingness-indicator leakage, since many TCGA-GBM patients without RNA-seq were profiled on microarray and would otherwise be identifiable from imputed values.

### Hospital-Level Splits (TCGA TSS)
TCGA barcodes follow `TCGA-XX-YYYY`, where `XX` is the Tissue Source Site (hospital). Splits in `src/data/splits.py` assign whole hospitals atomically to train, validation, or test, with checks asserting zero hospital, patient, or slide overlap.

| Split | Hospitals (TSS) | Patients | Slides | IDH-wt | IDH-mut non-codel | IDH-mut codel |
|---|---:|---:|---:|---:|---:|---:|
| Train | 26 | 364 | 364 | 114 | 148 | 102 |
| Val | 3 (`02, DU, R8`) | 87 | 87 | 26 | 37 | 24 |
| Test | 6 (`14, 41, EZ, F6, HT, W9`) | 117 | 117 | 34 | 52 | 31 |
| Total | 35 | 568 | 568 | 174 | 237 | 157 |

## 2. Models

All models are implemented in PyTorch and trained across 5 random seeds (`42, 123, 456, 789, 2026`) with class-weighted cross-entropy, AdamW, cosine learning rate decay, and early stopping on validation-hospital Macro AUROC. During training, bags are subsampled to at most 1,024 random tiles; validation and test inference use 100% of tiles per slide.

- `Clinical Only (MLP)`, `RNA-seq Only (MLP)`, `Clinical + RNA (MLP)`: two-layer MLP with LayerNorm, GELU, and dropout.
- `WSI Only (Gated ABMIL)`: tile projection followed by gated attention pooling (Ilse et al., 2018) with padded-bag masking.
- `WSI + Clinical (Gated)` and `WSI + Clin + RNA (Gated)`: gated multimodal unit combining the ABMIL slide representation and tabular/omic embedding via a learned sigmoid gate, with light modality dropout (`p = 0.10`) during training.
- `WSI + Clin + RNA (Concat)`: simple concatenation baseline to isolate the effect of gating.

## 3. Results on Unseen Test Hospitals

Metrics below are patient-level averages (mean +/- SD over 5 seeds) on the 6 held-out test hospitals (`n = 117`). Temperature scaling is fit strictly on the 3 validation hospitals (`n = 87`). Higher is better for AUROC, Balanced Accuracy, and Acc @ 80% Cov; lower is better for ECE, Brier, and AUGRC.

| Model | 3-Class Macro AUROC | 3-Class Bal. Acc | Binary IDH AUROC | ECE (Raw -> Cal) | Brier (Cal) | AUGRC | Acc @ 80% Cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clinical Only (MLP) | 0.696 +/- 0.009 | 0.512 +/- 0.020 | 0.759 +/- 0.025 | 0.132 -> 0.121 | 0.576 | 0.194 | 60.9% |
| WSI Only (Gated ABMIL) | 0.911 +/- 0.009 | 0.757 +/- 0.037 | 0.933 +/- 0.011 | 0.136 -> 0.097 | 0.328 | 0.065 | 84.3% |
| WSI + Clinical (Gated) | 0.913 +/- 0.005 | 0.748 +/- 0.015 | 0.926 +/- 0.007 | 0.149 -> 0.088 | 0.358 | 0.074 | 81.7% |
| RNA-seq Only (MLP) | 0.991 +/- 0.003 | 0.934 +/- 0.026 | 0.994 +/- 0.002 | 0.054 -> 0.053 | 0.115 | 0.009 | 98.3% |
| Clinical + RNA (MLP) | 0.990 +/- 0.002 | 0.925 +/- 0.008 | 0.995 +/- 0.003 | 0.059 -> 0.056 | 0.119 | 0.010 | 98.7% |
| WSI + Clin + RNA (Concat) | 0.984 +/- 0.004 | 0.914 +/- 0.020 | 0.988 +/- 0.005 | 0.060 -> 0.060 | 0.145 | 0.015 | 96.4% |
| WSI + Clin + RNA (Gated) | 0.985 +/- 0.001 | 0.907 +/- 0.014 | 0.988 +/- 0.002 | 0.076 -> 0.053 | 0.150 | 0.017 | 96.4% |

![Unimodal vs Multimodal Ablation and Calibration](figures/fig1_ablation_tss.png)

### Discussion

Gated ABMIL on frozen UNI2-h embeddings generalizes well across unseen clinical centers, reaching 0.911 3-class Macro AUROC and 0.933 binary IDH AUROC on the 6 held-out test hospitals without any fine-tuning of the vision backbone.

Multimodal fusion behaves differently depending on whether transcriptomics are available. In the pre-sequencing setting (`WSI + Clinical`), adding age, sex, and KPS leaves 3-class AUROC almost unchanged (0.913 vs 0.911), cuts variance across seeds (SD 0.005 vs 0.009), and improves calibrated ECE (0.088 vs 0.097), though balanced accuracy is slightly lower (0.748 vs 0.757). Once RNA-seq is included, `RNA-seq Only` (0.991 AUROC, 0.934 balanced accuracy) performs better than joint `WSI + Clin + RNA` (0.985 AUROC, 0.907 balanced accuracy). This makes biological and statistical sense: bulk expression directly tracks downstream glioma pathways, while slide embeddings carry extra noise from cross-hospital staining and scanner differences. Combining a noisier modality with a near-saturated one adds variance under shift, and the model partially down-weights the WSI branch accordingly (mean learned WSI gate drops from 0.54 in `WSI + Clinical` to 0.43 in `WSI + Clin + RNA`).

Post-hoc temperature scaling makes the largest difference on the pathology models, where raw ABMIL logits are overconfident on unseen hospitals. Fitting a single temperature parameter on the 3 validation hospitals reduces test ECE by 28.4% for `WSI Only` (0.136 -> 0.097, T = 1.95), 40.7% for `WSI + Clinical` (0.149 -> 0.088, T = 1.61), and 30.6% for `WSI + Clin + RNA (Gated)` (0.076 -> 0.053, T = 1.41).

## 4. Selective Abstention and Split Conformal Prediction

![Calibration, Selective Prediction, and Split Conformal Prediction](figures/fig2_calibration_selective.png)

Using calibrated maximum softmax probability as a confidence score, abstaining on the most uncertain cases substantially lowers error on unseen hospitals:
- For `WSI Only (Gated ABMIL)`, accuracy rises from `75.9%` at 100% coverage to `84.3%` at 80% coverage (a `34.7%` reduction in error rate, from `24.1%` to `15.7%`), `87.8%` at 70% coverage, and `93.6%` at 50% coverage.
- For `WSI + Clin + RNA (Gated)`, accuracy rises from `89.4%` at 100% coverage to `96.4%` at 80% coverage (`97.8%` at 70% coverage).

We also evaluate Split Conformal Prediction (LAC and Adaptive Prediction Sets / APS) calibrated on the validation hospitals and tested on the unseen test hospitals at `alpha = 0.10` (nominal 90% coverage):

| Model | APS Coverage | APS Avg Set Size | LAC Coverage | LAC Avg Set Size | LAC Singleton Rate | LAC Singleton Acc |
|---|---:|---:|---:|---:|---:|---:|
| WSI Only (Gated ABMIL) | 92.8% +/- 5.3% | 2.11 | 93.7% +/- 2.1% | 1.66 | 48.7% | 92.7% |
| WSI + Clinical (Gated) | 91.8% +/- 5.0% | 2.03 | 93.5% +/- 1.3% | 1.61 | 54.0% | 91.2% |
| WSI + Clin + RNA (Gated) | 91.5% +/- 3.7% | 1.34 | 85.5% +/- 5.3% | 0.91 | 91.3% | 93.7% |

APS stays above the nominal 90% target on all three models (`91.5%` to `92.8%`). Under LAC, `WSI + Clin + RNA (Gated)` undercovers slightly (`85.5%`) because validation-hospital logits are sharper than test-hospital logits (`val AUROC 0.996` vs `test AUROC 0.985`), leading to `8.7%` empty sets.

## 5. Spatial Attention Maps

Using the tile coordinates stored in the `.h5` files, we plot Gated-ABMIL attention percentiles on 4 unseen test-hospital slides: one confident prediction per WHO class and the lowest-confidence slide (`TCGA-HT-7695`, calibrated probabilities `[0.30, 0.34, 0.36]`) that selective abstention flags for review.

![Gated-ABMIL Spatial Attention Heatmaps](figures/fig3_attention_heatmaps.png)

## 6. Limitations

- Even though 6 distinct hospitals are held out for testing, `TSS-HT` makes up 101 of the 117 test patients because TCGA-LGG site sizes are very uneven. Multi-fold nested TSS cross-validation and testing on an external non-TCGA cohort (such as CPTAC-GBM) would give more balanced site-level estimates.
- Standard split conformal prediction assumes exchangeability between calibration and test sets, which does not strictly hold across hospitals. Weighted or class-conditional (Mondrian) conformal methods would be more reliable for clinical use.
- Each patient is represented by a single primary FFPE slide (`DX1` when available) with frozen UNI2-h features. Aggregating multiple slides per patient or fine-tuning the backbone could improve histopathology accuracy.
- Anatomical tumor location was missing in the cBioPortal export, and KPS was only available for 54.9% of patients. Adding pre-operative MRI features would likely complement histopathology better than basic demographics alone.

## 7. Repository Structure and Usage

```text
glioma-multimodal-mil/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml              # Hyperparameters, seeds, TSS split ratios
├── src/
│   ├── data/
│   │   ├── splits.py             # Deterministic hospital-level TSS splitting + leakage checks
│   │   └── dataset.py            # PyTorch MIL Dataset + train-only tabular/RNA preprocessing
│   ├── models/
│   │   ├── abmil.py              # Gated Attention-MIL with padded-bag masking
│   │   └── multimodal.py         # Tabular MLP + gated/concat multimodal fusion
│   ├── evaluation/
│   │   ├── calibration.py        # Post-hoc temperature scaling, ECE, Brier, 3-class + IDH metrics
│   │   └── selective.py          # Risk-Coverage, AURC, AUGRC, Split Conformal (LAC & APS)
│   └── train.py                  # Multi-seed training and patient-level evaluation
├── scripts/
│   ├── download_data.py          # Downloads cBioPortal labels/RNA-seq and HF UNI2-h .h5 files
│   ├── run_benchmark.py          # Runs the 7-model x 5-seed benchmark and exports attention maps
│   ├── generate_figures.py       # Generates the 3 figures in figures/
│   └── build_notebook.py         # Builds notebooks/analysis_figures.ipynb
├── notebooks/
│   └── analysis_figures.ipynb    # Reproduces tables and figures from saved results
├── tests/
│   └── test_pipeline.py          # Unit tests for splits, MIL masking, calibration, conformal
├── results/                      # Saved CSV/JSON benchmark and conformal outputs
└── figures/                      # Generated figures
```

### Quickstart

```bash
# 1. Environment setup
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 2. Unit tests (zero-leakage TSS splits, attention masking, calibration, conformal)
python tests/test_pipeline.py

# 3. Download TCGA-GBM/LGG labels, RNA-seq (cBioPortal), and UNI2-h embeddings (~5.0 GB)
python scripts/download_data.py --require-rna --workers 8

# 4. Run full 5-seed benchmark
python scripts/run_benchmark.py

# 5. Regenerate figures
python scripts/generate_figures.py
```

## References

- Ceccarelli et al., *Molecular Profiling Reveals Biologically Discrete Subsets and Pathways of Progression in Diffuse Glioma*, Cell (2016).
- Ilse, Tomczak & Welling, *Attention-based Deep Multiple Instance Learning*, ICML (2018).
- Chen et al., *Towards a general-purpose foundation model for computational pathology (UNI / UNI2-h)*, Nature Medicine (2024).
- Guo et al., *On Calibration of Modern Neural Networks*, ICML (2017).
- Romano, Sesia & Candes, *Classification with Valid and Adaptive Coverage*, NeurIPS (2020).
- Traub, Bungert, Luth, Baumgartner, Maier-Hein, Maier-Hein & Jaeger, *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*, arXiv (2024).
