# Leakage-Free and Collinearity-Aware Explainable Artificial Intelligence for Voice-Based Parkinson's Disease Diagnostics

[![CI](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-11%2F11_Passing-brightgreen.svg)](tests/)
[![Datasets](https://img.shields.io/badge/UCI_Datasets-Oxford_%26_Sakar-orange.svg)](data/README.md)

**Author:** Wasim Hezam · Department of Computer Science, Taiz University · December 2026 (`v1.1.0`)

An open, reproducible machine learning and quantitative Explainable Artificial Intelligence (XAI) audit across the two canonical UCI Parkinson's voice cohorts: **Oxford PD** (`195` recordings, `32` distinct subject identifiers, `22` features) and **Sakar PD** (`756` recordings, `252` distinct subjects, `753` features).

Rather than reporting accuracies inflated by repeated-measures speaker leakage or unvalidated saliency charts, this repository benchmarks **subject-disjoint evaluation** (tracking `ECE` calibration and a `752`-feature Sakar acoustics-only gender ablation) alongside **multi-seed XAI validity checks** (`K = 5` seeds across `LogReg`, `RandomForest`, `HistGB`, `SVM_RBF`, and `MLP`: cross-fold rank stability, Deletion/Median-Mask/Insertion/Grouped AOPC faithfulness, Adebayo label-randomization controls, SHAP–LIME agreement, and physiological-family Shapley grouping).

---

## Key Quantitative Results (10 Predictive Seeds × 5 Folds; `K = 5` XAI Seeds)

| Audit Dimension | Oxford PD (`32` subjects, `22` features) | Sakar PD (`252` subjects, `753` features) |
|---|---|---|
| **Pre-Split SMOTE Inflation** (`HistGB`) | `95.2%` BalAcc (`.989` AUC, `.027` ECE) $\rightarrow$ **`64.6%`** in-fold SMOTE (`+30.61 pp`, $p_{\text{Holm}} < .001$) | `96.1%` BalAcc (`.993` AUC, `.027` ECE) $\rightarrow$ **`75.3%`** in-fold SMOTE (`+20.85 pp`, $p_{\text{Holm}} < .001$) |
| **Speaker Leakage Inflation** (`HistGB`) | `86.7%` naive row BalAcc $\rightarrow$ **`65.1%`** subject-wise (`+21.65 pp`, $p_{\text{Holm}} < .001$) | `81.8%` naive row BalAcc $\rightarrow$ **`73.1%`** subject-wise (`+8.71 pp`, $p_{\text{Holm}} < .001$) |
| **Gender Confounder Ablation** | *Not applicable* (`22` acoustic predictors) | Excluding `gender` (`752f`) leaves `HistGB` steady (`74.8%` vs. `74.7%` SubjBalAcc; `.895` SubjAUC) |
| **Predictor Redundancy** | `24` pairs $\|\rho\| \ge .90$; `14/22` $\text{VIF} > 10$ (`10` clusters) | `4,441` pairs $\|\rho\| \ge .90$ (`294` hierarchical clusters) |
| **Raw SHAP Fold Stability** ($K=5$) | `.284 ± .070` (`LogReg`) – `.709 ± .045` (`SVM_RBF`) | `.402 ± .016` (`HistGB`) – `.619 ± .044` (`SVM_RBF`); Top-5 Jaccard `.044–.338` |
| **Acoustic-Family Grouped SHAP** ($K=5$) | **`.573`** (`LogReg`, $p_{\text{Holm}} = .024$), **`.705`** (`RF`, $p_{\text{Holm}} = .008$) | **`.857–.924`** across **all 5/5 models** (**$p_{\text{Holm}} \le 2.1 \times 10^{-5}$**, $d_z = 11.05–26.11$) |
| **LIME vs. SHAP & Faithfulness** | $\tau = .338–.424$ (`58%–69%` overlap); LIME Del `+.065–+.274` | **LIME collapses**: $\tau = .011–.026$, LIME Del `+.005–+.026`; SHAP Del `+.034–+.370`, Ins `+.031–+.204` |

Full statistical tables, external transfer analysis (`Oxford ↔ Sakar` across `train_only`, `RobustScaler`, `per_cohort`, and `quantile` scaling plus OOF Youden-$J$ recovery; `PPE` $\text{SMD} = +3.97$), Adebayo randomization sanity checks (`Oxford MLP` $\rho = .957$ warning), and `38` sequentially numbered references (`[1]–[38]`) appear in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md), with Times New Roman editable exports at [`docs/TECHNICAL_REPORT.docx`](docs/TECHNICAL_REPORT.docx) and [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf).

![Leakage Inflation Benchmark](docs/figures/fig1_leakage_inflation.png)

![Multi-Seed XAI Stability Comparison](docs/figures/fig3_xai_stability_comparison.png)

---

## Repository Layout

```text
├── .github/workflows/ci.yml               # Automated GitHub Actions pytest CI workflow
├── pyproject.toml & requirements.txt      # Standard Python packaging and dependencies
├── CITATION.cff                           # Machine-readable software citation metadata (v1.1.0)
├── config/benchmark.yaml                  # Seeds, CV splits, clustering threshold, K=5 XAI configuration
├── data/
│   ├── README.md                          # UCI DOIs, SHA-256 digests, and 32-subject verification
│   ├── raw/                               # Clean Oxford and Sakar CSV files
│   └── processed/                         # 16 harmonized cross-dataset feature extracts & metadata
├── docs/
│   ├── TECHNICAL_REPORT.{md,docx,pdf}     # Journal manuscript + editable Times New Roman DOCX & PDF
│   ├── verified_refs_input.json           # Audited DOIs verified against OpenAlex and Crossref
│   ├── tables/                            # Committed within-cohort, XAI, ablation & transfer CSV/JSON tables
│   └── figures/                           # 6 publication visualizations (fig1–fig6)
├── notebooks/
│   └── 01_end_to_end_walkthrough.ipynb    # Executed fresh-clone walkthrough loading committed docs/tables/
├── scripts/
│   └── export_report_docx_pdf.py          # Pandoc + OOXML + LibreOffice Times New Roman manuscript exporter
├── src/
│   ├── data_preprocessing/                # Dataset loaders, SHA-256 checks, harmonization, clustering
│   ├── models/                            # LogReg, RandomForest, HistGB, Calibrated SVM, MLP & benchmark
│   ├── xai_analysis/                      # SHAP/LIME extractors, multi-metric AOPC, sanity & grouped SHAP
│   ├── utils/                             # Paired statistics, Holm correction, figure generators
│   └── run_benchmark.py                   # Phase-cached CLI benchmark runner
└── tests/                                 # 11 automated leakage guards and XAI/statistics unit tests
```

---

## Quickstart

```bash
# 1. Install dependencies (pip or conda)
pip install -r requirements.txt && pip install -e .
# Alternative: conda env create -f environment.yaml && conda activate parkinsons-ml

# 2. Verify SHA-256 checksums, subject-disjoint leakage guards, and XAI invariants
pytest -v

# 3. Run the complete 10-seed benchmark, K=5 XAI audit, tables, and figures (uses .cache/ by default)
python -m src.run_benchmark

# 4. Regenerate editable Word/PDF manuscript exports after text edits
python scripts/export_report_docx_pdf.py
```

---

## Data Attribution & Citations

- **Oxford PD Dataset**: Little, M. A. (2007). UCI Machine Learning Repository (`CC BY 4.0`). DOI: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) · Primary paper: Little et al. (2009), [`10.1109/TBME.2008.2005954`](https://doi.org/10.1109/TBME.2008.2005954).
- **Parkinson's Disease Classification Dataset**: Sakar, C. O., et al. (2018). UCI Machine Learning Repository. DOI: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) · Primary paper: Sakar et al. (2019), [`10.1016/j.asoc.2018.10.022`](https://doi.org/10.1016/j.asoc.2018.10.022).
