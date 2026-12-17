"""Generate the ``notebooks/analysis_figures.ipynb`` notebook."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Calibrated Multimodal Glioma Subtyping Under Inter-Hospital Shift\n\n"
            "This notebook loads the saved outputs of `scripts/run_benchmark.py` and reproduces "
            "the split summary, multi-seed ablation tables, split conformal metrics, and figures.\n\n"
            "Cohort: 568 TCGA-GBM/LGG patients across 35 hospitals (UNI2-h FFPE tile embeddings, "
            "clinical covariates, and 216-gene neuro-oncology RNA-seq panel), evaluated under strict "
            "hospital-level TSS splits on the 3 WHO CNS5 classes (`IDH-wt`, `IDH-mut non-codel`, `IDH-mut codel`)."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "REPO_ROOT = Path('..').resolve()\n"
            "RESULTS_DIR = REPO_ROOT / 'results'\n"
            "FIGURES_DIR = REPO_ROOT / 'figures'\n\n"
            "with open(RESULTS_DIR / 'split_summary.json', 'r', encoding='utf-8') as f:\n"
            "    split_meta = json.load(f)\n"
            "pd.DataFrame(split_meta)[['split', 'n_hospitals', 'n_patients', 'n_slides', 'class_counts']]"
        ),
        nbf.v4.new_markdown_cell("## 1. Multi-Seed Ablation Summary (Unseen Test Hospitals)"),
        nbf.v4.new_code_cell(
            "summary = pd.read_csv(RESULTS_DIR / 'benchmark_summary.csv')\n"
            "cols = [\n"
            "    'label',\n"
            "    'cal_macro_auroc_mean', 'cal_macro_auroc_std',\n"
            "    'cal_balanced_accuracy_mean', 'cal_balanced_accuracy_std',\n"
            "    'cal_idh_auroc_mean', 'cal_idh_auroc_std',\n"
            "    'raw_ece_mean', 'cal_ece_mean',\n"
            "    'cal_brier_mean', 'cal_augrc_mean',\n"
            "]\n"
            "summary[cols].round(4)"
        ),
        nbf.v4.new_markdown_cell("## 2. Split Conformal Prediction Under Inter-Hospital Shift"),
        nbf.v4.new_code_cell(
            "conf = pd.read_csv(RESULTS_DIR / 'conformal_summary.csv')\n"
            "conf[(conf['method'].isin(['aps', 'lac'])) & (conf['alpha'].isin([0.05, 0.10, 0.15]))][\n"
            "    ['label', 'method', 'alpha', 'target_coverage', 'empirical_coverage_mean', 'avg_set_size_mean', 'singleton_rate_mean', 'singleton_accuracy_mean']\n"
            "].round(4)"
        ),
        nbf.v4.new_markdown_cell("## 3. Regenerate and Display Figures"),
        nbf.v4.new_code_cell(
            "import sys\n"
            "sys.path.insert(0, str(REPO_ROOT))\n"
            "from scripts.generate_figures import main as generate_figures\n"
            "generate_figures()\n\n"
            "for fig_name in ['fig1_ablation_tss.png', 'fig2_calibration_selective.png', 'fig3_attention_heatmaps.png']:\n"
            "    p = FIGURES_DIR / fig_name\n"
            "    if p.exists():\n"
            "        print(fig_name)\n"
            "        display(Image(filename=str(p)))"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    out_path = REPO_ROOT / "notebooks" / "analysis_figures.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
