# PFA Defect Factor Analysis – MFE411TC Coursework 2

Data-driven analysis of defect factors in a cutting/grinding process,
reproducing and extending the reference PFA (Process Factor Analysis)
report for product Yyx.

**Research question:** Which process variables (grinding parameters,
air/water knife pressures, grinding disc usage counters) have the
greatest influence on the binary defect outcome Y, and can we derive a
data-driven grinding disc replacement threshold that reduces the
defect rate?

## Method (Route B: reproduce a baseline, then improve it)

1. **Reproduction of the reference report**
   - Pearson correlation heat map and class balance inspection.
   - Random Forest and XGBoost classifiers for the defect outcome.
   - SHAP (TreeExplainer) global feature ranking.
   - Defect-rate-per-usage-bin analysis for the top grinding disc
     usage counter, yielding a replacement threshold recommendation.
2. **Isolated improvement: class imbalance handling**
   - The dataset contains ~27% defects, an issue the reference report
     does not address. An `XGBoost (balanced)` model with
     `scale_pos_weight = negatives / positives` is compared fairly
     against the unmodified XGBoost under an identical protocol
     (same stratified split, same hyper-parameters, same seed).
3. **Reference baseline**
   - A standardised logistic regression provides the simple baseline
     that the tree ensembles must outperform.
4. **Robustness checks**
   - Stratified 5-fold cross-validation (mean and standard deviation) to
     show the results are not an artefact of one train/test split.
   - Multi-seed refitting (3 seeds) to test whether the SHAP top-5 factor
     ranking is stable rather than seed-dependent.

## Repository structure

```
MFE411TC_PFA/
├── main.py                # End-to-end entry point (python main.py)
├── build_report.py        # Generates report.docx from the outputs
├── build_slides.py        # Generates presentation.pptx (8 slides)
├── src/
│   ├── config.py          # Paths, seed, split and analysis parameters
│   ├── data.py            # Loading, quality checks, stratified split
│   ├── eda.py             # Class balance, correlation heat map, summary
│   ├── modeling.py        # Baseline, RF/XGBoost, balanced XGBoost, metrics
│   ├── interpret.py       # SHAP ranking and usage threshold analysis
│   └── robustness.py      # 5-fold CV and multi-seed SHAP stability
├── data/                  # NOT included in the repository (confidential)
├── outputs/               # Generated figures and aggregated tables
├── requirements.txt       # Python dependencies
└── README.md
```

## Data confidentiality

The dataset `Cut.csv` is confidential coursework material and is
**excluded from this repository** via `.gitignore`. To reproduce the
analysis, place `Cut.csv` in the `data/` folder locally. All exported
outputs are aggregated tables and plots; no individual records are
disclosed.

## How to run

Tested with Python 3.12 on Windows.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place Cut.csv into the data/ folder, then run the full pipeline
python main.py
```

In PyCharm: open this folder as a project, select `.venv` as the
interpreter, open `main.py` and press Run.

## Outputs (written to `outputs/`)

| File | Content |
|---|---|
| `eda_target_distribution.png` | Class balance of the defect outcome |
| `eda_correlation_heatmap.png` | Pearson correlation heat map |
| `eda_correlation_with_Y.csv` | Correlation of each variable with Y |
| `eda_data_summary.csv` | Aggregated descriptive statistics |
| `model_metrics.csv` | Accuracy/Precision/Recall/F1/ROC-AUC/PR-AUC/MAE per model |
| `model_roc_curves.png` | ROC comparison of all models |
| `model_confusion_matrix.png` | Confusion matrix of the improved model |
| `shap_feature_importance.csv` | Mean absolute SHAP value per variable |
| `shap_summary_bar.png` | Global SHAP factor ranking (top 15) |
| `shap_summary_beeswarm.png` | Magnitude and direction of SHAP effects |
| `usage_threshold_analysis.csv/.png` | Defect rate per usage bin + suggested replacement threshold |
| `robustness_cv_results.csv` | 5-fold CV mean/std of ROC-AUC, F1, accuracy |
| `robustness_cv_roc_auc.png` | Cross-validated ROC-AUC with error bars |
| `robustness_shap_stability.csv` | Top-5 SHAP factor selection rate across 3 seeds |

## Reproducibility

- Fixed random seed (`RANDOM_STATE = 42` in `src/config.py`) for the
  split and all models.
- Stratified 80/20 train/test split; all reported metrics refer to the
  held-out test set.
- All paths are relative; no credentials or private absolute paths are
  present in the code.

## Declaration of AI assistance

AI assistance (tool: Trae IDE agent) was used to draft the code
structure and implementation. The analysis logic was reviewed against
the reference PFA report, and all results were generated by executing
the code locally and checked for consistency before inclusion in the
report.
