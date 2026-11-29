# Leakage-Free & Collinearity-Aware XAI Benchmark for Voice-Based Parkinson's Diagnostics

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Leakage_Guard_Tests-8%2F8_Passing-brightgreen.svg)](tests/test_leakage_guards.py)
[![Datasets](https://img.shields.io/badge/UCI_Datasets-Oxford_%26_Sakar-orange.svg)](data/README.md)

An end-to-end, reproducible machine learning and **Explainable AI (XAI)** auditing framework across the two standard UCI Parkinson's voice cohorts (**Oxford PD**: `195` recordings / `32` subject IDs; **Sakar PD**: `756` recordings / `252` subject IDs).

Rather than publishing inflated accuracies caused by repeated-measures speaker leakage and pre-split SMOTE, this repository benchmarks **clean subject-disjoint evaluation** alongside **quantitative XAI validity auditing** (cross-fold rank stability, deletion faithfulness, SHAP–LIME agreement, and collinearity-grouped Shapley attribution).

---

## Key Empirical Findings (10 Seeds × 5 Folds)

| Finding | Oxford PD (`32` subjects, `22` features) | Sakar PD (`252` subjects, `753` features) |
|---|---|---|
| **Pre-Split SMOTE Inflation** (`HistGB`) | `95.2%` BalAcc (`.989` AUC) $\rightarrow$ **`64.6%`** in-fold SMOTE (`+30.61 pp`, $p_{\text{Holm}} < .001$) | `96.1%` BalAcc (`.993` AUC) $\rightarrow$ **`75.3%`** in-fold SMOTE (`+20.85 pp`, $p_{\text{Holm}} < .001$) |
| **Speaker Leakage Inflation** (`HistGB`) | `86.7%` naive row BalAcc $\rightarrow$ **`65.1%`** subject-wise (`+21.65 pp`, $p_{\text{Holm}} < .001$) | `81.8%` naive row BalAcc $\rightarrow$ **`73.1%`** subject-wise (`+8.71 pp`, $p_{\text{Holm}} < .001$) |
| **Multicollinearity Burden** | `24` pairs $\|\rho\| \ge .90$; `14/22` $\text{VIF} > 10$ | `4,441` pairs $\|\rho\| \ge .90$ |
| **Raw SHAP Fold Stability** ($\rho$) | `.247` (`LogReg`) – `.701` (`SVM_RBF`) | `.403` (`HistGB`) – `.516` (`RandomForest`); Top-5 Jaccard `.044–.312` |
| **Acoustic-Family Grouped SHAP** ($\rho$) | **`.640`** (`LogReg`), **`.714`** (`RF`), **`.754`** (`SVM_RBF`) | **`.832`** (`LogReg`), **`.802`** (`RF`), **`.915`** (`HistGB`) |
| **SHAP vs. LIME Agreement** ($\tau$ / Top-5) | $\tau = .275\text{–}.434$ (`49%–70%` overlap); LIME $\text{AOPC}_{\text{excess}} = +.060\text{–}+.285$ | **LIME collapses**: $\tau = .010\text{–}.022$ (`2.7%–17.8%` overlap); $\text{AOPC}_{\text{excess}} = +.004\text{–}+.036$ |

> Full methodology, Holm-adjusted paired tests, cross-dataset transfer diagnostics (`PPE` $\text{SMD} = +3.97$), and APA 7th tables are in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

![Validation Regime Impact](docs/figures/fig1_leakage_inflation.png)

![XAI Stability Comparison](docs/figures/fig3_xai_stability_comparison.png)

---

## Repository Structure

```text
├── config/benchmark.yaml                  # Seeds, CV splits, clustering threshold, XAI audit config
├── data/
│   ├── README.md                          # Verified UCI DOIs, SHA-256 digests, schema audit (32 vs 31 IDs)
│   ├── raw/                               # Clean Oxford & Sakar CSV files
│   └── processed/                         # 16 harmonized cross-dataset tables & metadata
├── docs/
│   ├── TECHNICAL_REPORT.md                # Full APA 7th report & 2025-2026 literature context
│   ├── tables/                            # Summary CSV tables for within- & cross-dataset runs
│   └── figures/                           # 5 publication-grade benchmark visualizations
├── notebooks/
│   └── 01_end_to_end_walkthrough.ipynb    # Executed notebook with inline tables & charts
├── src/
│   ├── data_preprocessing/                # Loaders, SHA-256 checks, harmonization, clustering
│   ├── models/                            # LogReg, RandomForest, HistGB, Calibrated SVM, MLP & benchmark
│   ├── xai_analysis/                      # SHAP/LIME extractors, stability/AOPC faithfulness, grouped SHAP
│   ├── utils/                             # Paired stats, Holm correction, figure generators
│   └── run_benchmark.py                   # Single CLI entry point
└── tests/                                 # Automated pytest leakage guards & XAI unit checks
```

---

## Quickstart

```bash
# 1. Create / activate environment
conda env create -f environment.yaml
conda activate parkinsons-ml

# 2. Verify data checksums, subject-disjoint leakage guards, and XAI invariants
pytest -v

# 3. Run the complete 10-seed benchmark, XAI audit, tables, and figures
python -m src.run_benchmark
```

---

## Data Attribution & Citations

- **Oxford PD Dataset**: Little, M. A. (2007). UCI Machine Learning Repository (`CC BY 4.0`). DOI: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74)
- **Parkinson's Disease Classification Dataset**: Sakar, C. O., et al. (2018). UCI Machine Learning Repository. DOI: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X)
