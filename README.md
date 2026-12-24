# Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics

[![CI](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/wasimhezam/pd_xai_voice_diagnostics/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-14%2F14_Passing-brightgreen.svg)](tests/)
[![Datasets](https://img.shields.io/badge/UCI_Datasets-Oxford_%26_Sakar-orange.svg)](data/README.md)

**Author:** Wasim Hezam · Department of Computer Science, Taiz University · December 2026 (`v1.1.0`)

An open, reproducible quantitative Explainable Artificial Intelligence (XAI) audit across the two canonical UCI Parkinson's voice cohorts: **Oxford PD** (`195` recordings, `32` distinct subject identifiers, `22` features) and **Sakar PD** (`756` recordings, `252` distinct subjects, `753` features).

Enforcing participant-disjoint splitting (`StratifiedGroupKFold`), `ECE` calibration tracking, `gender` confounder removal (`752`-feature Sakar acoustics-only control), and external threshold adaptation strictly as the **prerequisite clean validation baseline**, this benchmark isolates **why post-hoc voice explanations fail**: cross-fold raw SHAP instability across `K = 5` audit seeds, high-dimensional LIME causal breakdown, small-sample neural randomization invariance under Adebayo sanity checks, and statistical remediation via additive physiological-family Shapley grouping (`LogReg`, `RandomForest`, `HistGB`, `SVM_RBF`, `MLP`).

---

## Key Quantitative Results (`K = 5` XAI Audit Seeds; `10` Baseline Seeds × 5 Folds)

| Audit Dimension | Oxford PD (`32` subjects, `22` features) | Sakar PD (`252` subjects, `753` features) |
|---|---|---|
| **Predictor Redundancy** | `24` pairs $\|\rho\| \ge .90$; `14/22` $\text{VIF} > 10$ (`10` clusters) | `4,441` pairs $\|\rho\| \ge .90$ (`294` hierarchical clusters) |
| **Raw SHAP Fold Stability** ($K=5$) | `.284 ± .070` (`LogReg`) – `.709 ± .045` (`SVM_RBF`) | `.402 ± .016` (`HistGB`) – `.619 ± .044` (`SVM_RBF`); Top-5 Jaccard `.044–.092` (`MLP`/`SVM_RBF`/`LogReg`) |
| **Acoustic-Family Grouped SHAP** ($K=5$) | **`.573`** (`LogReg`, $p_{\text{Holm}} = .024$), **`.705`** (`RF`, $p_{\text{Holm}} = .008$) | **`.857–.924`** across **all 5/5 models** (**$p_{\text{Holm}} \le 2.1 \times 10^{-5}$**, $d_z = 11.05–26.11$) |
| **LIME vs. SHAP & Faithfulness** | $\tau = .337–.424$ (`57.7%–69.1%` overlap); LIME Del `+.065–+.274` | **LIME collapses**: $\tau = .011–.026$, LIME Del `+.005–+.026`; SHAP Del `+.034–+.370`, Ins `+.031–+.204` |
| **Adebayo Sanity Check** (`RandSHAP`) | `LogReg`/`HistGB`/`SVM_RBF` collapse; **`Oxford MLP` $\rho = .957$** (`+.098` vs. `+.100`) | All core models collapse (`-.0001` to `-.0155`; `MLP` `+.073 → +.040`) |
| **Prerequisite Speaker Leakage** (`HistGB`) | `86.7%` naive row BalAcc $\rightarrow$ **`65.1%`** subject-wise (`+21.65 pp`, $p_{\text{Holm}} < .001$) | `81.8%` naive row BalAcc $\rightarrow$ **`73.1%`** subject-wise (`+8.71 pp`, $p_{\text{Holm}} < .001$) |
| **Prerequisite Pre-Split SMOTE** (`HistGB`) | `95.2%` BalAcc (`.027` ECE) $\rightarrow$ clean `.157` ECE (`+30.61 pp` vs. in-fold SMOTE, $p_{\text{Holm}} < .001$) | `96.1%` BalAcc (`.027` ECE) $\rightarrow$ **`75.3%`** in-fold SMOTE (`+20.85 pp`, $p_{\text{Holm}} < .001$) |
| **Prerequisite Gender Control** | *Not applicable* (`22` acoustic predictors) | Excluding `gender` (`752f`) leaves `HistGB` steady (`74.8%` vs. `74.7%` SubjBalAcc; `.895` SubjAUC) |

Full statistical tables, external transfer analysis (`Oxford ↔ Sakar` with `2,000`-resample subject-stratified `95%` bootstrap CIs—e.g., `Sakar → Oxford` `LogReg` strict AUC `.802 [.599, .953]` and Youden Balanced Accuracy `75.0% [56.2%, 91.7%]`; `PPE` $\text{SMD} = +3.97$), journal declarations (`CRediT`, *Ethics Exemption*, *TRIPOD+AI* adherence matrix), and `39` sequentially numbered references (`[1]–[39]`) appear in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md), with Times New Roman editable camera-ready and double-blind exports at [`docs/TECHNICAL_REPORT.docx`](docs/TECHNICAL_REPORT.docx), [`docs/TECHNICAL_REPORT.pdf`](docs/TECHNICAL_REPORT.pdf), [`docs/TECHNICAL_REPORT_BLINDED.docx`](docs/TECHNICAL_REPORT_BLINDED.docx), and [`docs/TECHNICAL_REPORT_BLINDED.pdf`](docs/TECHNICAL_REPORT_BLINDED.pdf).

![Multi-Seed XAI Stability Comparison](docs/figures/fig3_xai_stability_comparison.png)

![Faithfulness, Sanity Checks, and Gender Control](docs/figures/fig6_faithfulness_sanity_and_gender.png)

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
│   ├── TECHNICAL_REPORT_BLINDED.{docx,pdf} # Anonymized manuscript & metadata copy for double-blind review
│   ├── COVER_LETTER.{md,docx,pdf}         # Ready cover letter (Biomedical Signal Processing and Control)
│   ├── TITLE_PAGE.{md,docx,pdf}           # Standalone Title Page & declarations for double-blind portals
│   ├── HIGHLIGHTS.{md,docx,pdf}           # Standalone <=85-char Elsevier Highlights upload file
│   ├── SUBMISSION_PACKAGE.md              # Step-by-step Editorial Manager guide, alternates & waiver rules
│   ├── verified_refs_input.json           # Audited DOIs verified against OpenAlex and Crossref
│   ├── tables/                            # Committed within-cohort, XAI, ablation & transfer CSV/JSON tables
│   └── figures/                           # 600-DPI PNGs (fig1–fig6) + vector/{pdf,svg} editable exports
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
└── tests/                                 # 14 automated leakage guards and XAI/statistics unit tests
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

## How to Cite

Cite the v1.1.0 release. The manuscript is submitted; update the entry with the journal reference once it is accepted.

```bibtex
@software{hezam_pd_xai_voice_diagnostics_2026,
  author    = {Hezam, Wasim},
  title     = {Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics},
  month     = dec,
  year      = 2026,
  publisher = {GitHub},
  version   = {1.1.0},
  url       = {https://github.com/wasimhezam/pd_xai_voice_diagnostics}
}
```

Machine-readable citation metadata is in [`CITATION.cff`](CITATION.cff).

---

## Data Attribution & Citations

- **Oxford PD Dataset**: Little, M. A. (2007). UCI Machine Learning Repository (`CC BY 4.0`). DOI: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) · Primary paper: Little et al. (2009), [`10.1109/TBME.2008.2005954`](https://doi.org/10.1109/TBME.2008.2005954).
- **Parkinson's Disease Classification Dataset**: Sakar, C. O., et al. (2018). UCI Machine Learning Repository. DOI: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) · Primary paper: Sakar et al. (2019), [`10.1016/j.asoc.2018.10.022`](https://doi.org/10.1016/j.asoc.2018.10.022).
