# Leakage-Free & Collinearity-Aware XAI Benchmark for Voice-Based Parkinson's Diagnostics

[![CI](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-11%2F11_Passing-brightgreen.svg)](tests/)
[![Datasets](https://img.shields.io/badge/UCI_Datasets-Oxford_%26_Sakar-orange.svg)](data/README.md)

An end-to-end, reproducible machine learning and **Explainable AI (XAI)** auditing framework across the two standard UCI Parkinson's voice cohorts (**Oxford PD**: `195` recordings / `32` subject IDs / `22` features; **Sakar PD**: `756` recordings / `252` subject IDs / `753` features).

Rather than publishing inflated accuracies caused by repeated-measures speaker leakage and pre-split SMOTE, this repository benchmarks **clean subject-disjoint evaluation** (including **ECE calibration** and **Sakar acoustics-only gender ablation**) alongside **multi-seed quantitative XAI validity auditing** (`K = 5` seeds across all 5 model families: cross-fold rank stability, Deletion/Median-Mask/Insertion/Grouped AOPC faithfulness, Adebayo label-randomization sanity checks, SHAP–LIME agreement, and collinearity-grouped Shapley attribution).

---

## Key Empirical Findings (10 Benchmark Seeds × 5 Folds; `K = 5` XAI Seeds)

| Finding | Oxford PD (`32` subjects, `22` features) | Sakar PD (`252` subjects, `753` features) |
|---|---|---|
| **Pre-Split SMOTE Inflation** (`HistGB`) | `95.2%` BalAcc (`.989` AUC, `.027` ECE) $\rightarrow$ **`64.6%`** in-fold SMOTE (`+30.61 pp`, $p_{\text{Holm}} < .001$) | `96.1%` BalAcc (`.993` AUC, `.027` ECE) $\rightarrow$ **`75.3%`** in-fold SMOTE (`+20.85 pp`, $p_{\text{Holm}} < .001$) |
| **Speaker Leakage Inflation** (`HistGB`) | `86.7%` naive row BalAcc $\rightarrow$ **`65.1%`** subject-wise (`+21.65 pp`, $p_{\text{Holm}} < .001$) | `81.8%` naive row BalAcc $\rightarrow$ **`73.1%`** subject-wise (`+8.71 pp`, $p_{\text{Holm}} < .001$) |
| **Sakar Gender Confounder Ablation** | *N/A* | Dropping `gender` (`752f`) preserves `HistGB` (`74.8%` vs. `74.7%` SubjBalAcc; `.895` SubjAUC) |
| **Multicollinearity Burden** | `24` pairs $\|\rho\| \ge .90$; `14/22` $\text{VIF} > 10$ | `4,441` pairs $\|\rho\| \ge .90$ (`294` hierarchical clusters) |
| **Raw SHAP Fold Stability** ($K=5$) | `.284 ± .070` (`LogReg`) – `.709 ± .045` (`SVM_RBF`) | `.402 ± .016` (`HistGB`) – `.619 ± .044` (`SVM_RBF`); Top-5 Jaccard `.044–.338` |
| **Acoustic-Family Grouped SHAP** ($K=5$) | **`.573`** (`LogReg`, $p=.024$), **`.705`** (`RF`, $p=.008$) | **`.857–.924`** across **all 5/5 models** (**$p_{\text{Holm}} \le 2.1 \times 10^{-5}$**, $d_z = 11.1–26.1$) |
| **SHAP vs. LIME & Multi-Metric AOPC** | $\tau = .338\text{–}.424$ (`58%–69%` overlap); LIME Del `+.065–+.274` | **LIME collapses**: $\tau = .011\text{–}.026$, LIME Del `+.005–+.026`; SHAP Del `+.034–+.370`, Ins `+.031–+.204` |

> Full methodology, Holm–Bonferroni paired tests, Youden-$J$ / quantile cross-dataset transfer diagnostics (`PPE` $\text{SMD} = +3.97$), Adebayo randomization checks, and APA 7th tables are in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) (plus editable [`docs/TECHNICAL_REPORT.docx`](docs/TECHNICAL_REPORT.docx) and [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf)).

![Validation Regime Impact](docs/figures/fig1_leakage_inflation.png)

![XAI Stability Comparison](docs/figures/fig3_xai_stability_comparison.png)

---

## Repository Structure

```text
├── .github/workflows/ci.yml               # Automated GitHub Actions pytest CI workflow
├── pyproject.toml & requirements.txt      # Standard Python packaging & dependencies
├── CITATION.cff                           # Machine-readable software citation metadata
├── config/benchmark.yaml                  # Seeds, CV splits, clustering threshold, K=5 XAI audit config
├── data/
│   ├── README.md                          # Verified UCI DOIs, SHA-256 digests, schema audit (32 vs 31 IDs)
│   ├── raw/                               # Clean Oxford & Sakar CSV files
│   └── processed/                         # 16 harmonized cross-dataset tables & metadata
├── docs/
│   ├── TECHNICAL_REPORT.{md,docx,pdf}     # Full report + editable Word & PDF exports
│   ├── verified_refs_input.json           # Audited bibliography metadata
│   ├── tables/                            # Committed benchmark, XAI, ablation & transfer CSV/JSON tables
│   └── figures/                           # 6 publication-grade benchmark visualizations
├── notebooks/
│   └── 01_end_to_end_walkthrough.ipynb    # Fresh-clone runnable walkthrough loading docs/tables/
├── scripts/
│   └── export_report_docx_pdf.py          # Pandoc + OOXML + LibreOffice styled exporter
├── src/
│   ├── data_preprocessing/                # Loaders, SHA-256 checks, harmonization, clustering
│   ├── models/                            # LogReg, RandomForest, HistGB, Calibrated SVM, MLP & benchmark
│   ├── xai_analysis/                      # SHAP/LIME extractors, multi-metric AOPC, sanity & grouped SHAP
│   ├── utils/                             # Paired stats, Holm correction, figure generators
│   └── run_benchmark.py                   # Phase-cached CLI entry point
└── tests/                                 # Automated pytest leakage guards & XAI/stats unit checks (11 tests)
```

---

## Quickstart

```bash
# 1. Create / activate environment (pip or conda)
pip install -r requirements.txt && pip install -e .
# OR: conda env create -f environment.yaml && conda activate parkinsons-ml

# 2. Verify data checksums, subject-disjoint leakage guards, and XAI invariants
pytest -v

# 3. Run the complete 10-seed benchmark, K=5 XAI audit, tables, and figures (uses .cache/ by default)
python -m src.run_benchmark
```

---

## Data Attribution & Citations

- **Oxford PD Dataset**: Little, M. A. (2007). UCI Machine Learning Repository (`CC BY 4.0`). DOI: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) · Paper: Little et al. (2009), [`10.1109/TBME.2008.2005954`](https://doi.org/10.1109/TBME.2008.2005954)
- **Parkinson's Disease Classification Dataset**: Sakar, C. O., et al. (2018). UCI Machine Learning Repository. DOI: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) · Paper: Sakar et al. (2019), [`10.1016/j.asoc.2018.10.022`](https://doi.org/10.1016/j.asoc.2018.10.022)
