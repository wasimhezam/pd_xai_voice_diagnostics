# Leakage-Free & Collinearity-Aware Explainable AI Benchmark for Voice-Based Parkinson's Disease Diagnostics

**Author**: Wasim Hezam (Department of Computer Science, Taiz University)  
**Repository**: [`wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)  
**Date**: November 2026  

---

## Executive Summary

Machine learning studies on public Parkinson's disease (PD) voice datasets routinely report accuracies above 95% alongside post-hoc SHAP and LIME feature-importance plots. Recent 2026 literature audits warn that descriptive visual plots dominate XAI reporting without formal fidelity checks (Rettori et al., 2026) and that participant leakage inflates predictive performance on repeated-measures voice cohorts (Intelligence-Based Medicine, 2026; Engineering Reports, 2026).

This end-to-end benchmark extends the leakage audit directly into **quantitative Explainable AI (XAI) validity** across both standard UCI voice cohorts—**Oxford PD** (`195` recordings, `32` distinct subject IDs, `22` features) and **Sakar PD** (`756` recordings, `252` distinct subjects, `753` features)—evaluated across 10 random seeds, 5 validation regimes, 5 model families, and cross-dataset transfer:

1. **Leakage Inflation (`10 seeds, df = 9`)**: Recording-level splitting (`StratifiedKFold`) inflates Balanced Accuracy by `+5.59` to `+21.65` percentage points (pp) on Oxford and `+3.96` to `+8.71` pp on Sakar ($p_{\text{Holm}} \le .004$). Applying SMOTE before splitting (`naive_presplit_smote`) inflates Balanced Accuracy by `+16.42` to `+33.17` pp on Oxford and `+20.67` to `+25.52` pp on Sakar ($p_{\text{Holm}} < .001$), manufacturing apparent 94%–96% accuracy where strictly leakage-free subject-wise Balanced Accuracy reaches only `61.3%–69.1%` (Oxford) and `70.2%–75.6%` (Sakar; `77.2%` subject-aggregated with `HistGB`).
2. **Severe Multicollinearity & Raw SHAP Fold Instability**: Oxford contains `24` feature pairs with $|\rho| \ge .90$ and `14/22` features with $\text{VIF} > 10$ (up to $1.51 \times 10^7$); Sakar contains `4,441` feature pairs with $|\rho| \ge .90$. Across subject-disjoint folds, raw feature SHAP rank stability averages only $\rho = .247\text{–}.701$ on Oxford and $\rho = .403\text{–}.516$ on Sakar (`Top-5` Jaccard overlap `.044–.312` on Sakar).
3. **High-Dimensional LIME Collapse**: On 22-feature Oxford, LIME shows moderate alignment with SHAP ($\tau = .275\text{–}.434$) and positive deletion faithfulness ($\text{AOPC}_{\text{excess}} = +.060\text{ to }+.285$). On 753-feature Sakar, LIME collapses to near-random deletion faithfulness ($\text{AOPC}_{\text{excess}} = +.0036\text{ to }+.0360$) and near-zero agreement with SHAP ($\tau = .010\text{–}.022$, Top-5 overlap `2.7%–17.8%`).
4. **Collinearity-Aware Grouped Shapley Remediation**: Aggregating Shapley attributions across established physiological vocal families (exploiting Shapley additivity) improves cross-fold stability on Sakar from $\rho = .403\text{–}.516$ (raw) to **$\rho = .802\text{–}.915$** (`Top-3` family Jaccard up to `1.000` on `RandomForest`), and raises `LogReg` stability on Oxford from $\rho = .247$ to **$\rho = .640$**.

---

## 1. Background & Methodological Context

Rettori et al. (2026) surveyed 36 XAI studies on non-invasive PD digital biomarkers (2021–2025) and found that nearly half offered only descriptive visual inspection of SHAP or LIME charts, only six applied quantitative XAI evaluations, and formal explanation fidelity testing was absent. Simultaneously, 2026 reproducibility studies documented that naive row-level cross-validation on repeated-measures voice datasets rewards speaker memorization rather than disease generalization, and demonstrated asymmetric cross-dataset collapse between Oxford and Sakar (Intelligence-Based Medicine, 2026; Engineering Reports, 2026; Digital Health, 2026).

While predictive leakage is now established, three operational questions remain largely unquantified in open-source benchmarks:
1. How strongly do **recording-level splitting** and **pre-split SMOTE** inflate Balanced Accuracy, ROC-AUC, and Brier calibration relative to in-fold SMOTE and sample-weighted subject-wise CV?
2. How much do **collinearity** and **high dimensionality** degrade **SHAP fold stability**, **SHAP–LIME instance-level agreement**, and **deletion faithfulness (AOPC)**?
3. Does **domain-grouped Shapley aggregation** stabilize clinical biomarker rankings without sacrificing model faithfulness?

---

## 2. Datasets & Preprocessing Audit

All raw CSV checksums are verified in [`datasets.py`](../src/data_preprocessing/datasets.py) and documented in [`data/README.md`](../data/README.md):

| Cohort | Verified DOI | Recordings | Unique Subjects | Class Balance (Subjects) | Predictors | Collinear Pairs ($\|\rho\| \ge .90$) |
|---|---|---:|---:|---|---:|---:|
| **Oxford PD** | `10.24432/C59C74` | 195 | **32** *(24 PD / 8 HC)* | 75.0% PD | 22 | 24 (`14/22` $\text{VIF} > 10$) |
| **Sakar PD** | `10.24432/C5MS4X` | 756 | **252** *(188 PD / 64 HC)* | 74.6% PD | 753 | 4,441 |

**Empirical Schema Audit**: Although `parkinsons.names` describes 31 individuals (23 PD, 8 healthy), parsing the `phon_R01_Sxx` participant identifier in `parkinsons.data` yields **`32` distinct subject identifiers** (`24` PD, `8` HC, 6–7 recordings per speaker), consistent with the recent reproducibility note in *Intelligence-Based Medicine* (2026). Both raw datasets contain zero missing values.

![Oxford Collinearity Heatmap](figures/fig2_collinearity_clusters.png)

---

## 3. Experimental Design & Leakage Guards

Automated unit tests in [`tests/test_leakage_guards.py`](../tests/test_leakage_guards.py) verify zero subject overlap across train and test folds and invariance of scaling/resampling to held-out test values. Five model families—`LogReg`, `RandomForest`, `HistGB` (`max_features=0.3`, `l2_regularization=1.0`), `SVM_RBF` (`CalibratedClassifierCV`), and `MLP` (`early_stopping=True`)—were benchmarked across **10 seeds (`42..51`)** and 5-fold CV under five regimes:

1. `naive_presplit_smote`: Applies `SMOTE` to the full dataset before `StratifiedKFold` (simulating double leakage).
2. `naive_row`: Applies `StratifiedKFold` on individual recordings (speaker leakage).
3. `subject_wise`: Strict `StratifiedGroupKFold` grouped by participant ID with train-only `StandardScaler`.
4. `subject_wise_smote`: Strict `StratifiedGroupKFold` with `SMOTE` restricted to each training fold via `imblearn.pipeline.Pipeline`.
5. `subject_wise_weighted`: Strict `StratifiedGroupKFold` with balanced inverse-frequency sample weights during fitting.

Cross-dataset transfer (`Oxford ↔ Sakar`) aligned the 16 shared acoustic descriptors ([`shared_16_features_metadata.csv`](../data/processed/shared_16_features_metadata.csv)) under strict `train_only_scaler` vs. `per_cohort_transductive_scaler` sensitivity evaluation.

---

## 4. Predictive Benchmark Results

### 4.1 Within-Dataset Performance (10-Seed Means)

Full tabular summaries are saved in [`oxford_within_summary.csv`](tables/oxford_within_summary.csv) and [`sakar_within_summary.csv`](tables/sakar_within_summary.csv).

#### Oxford PD (`195` recordings, `32` subjects)
| Model | `naive_presplit_smote` (BalAcc / AUC) | `naive_row` (BalAcc / AUC) | `subject_wise` (BalAcc / AUC) | `subject_wise` Subject-Agg (BalAcc / AUC) | `subject_wise_weighted` (BalAcc / AUC) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 82.9% / .927 | 76.7% / .889 | 67.6% / .741 | 71.2% / .728 | 64.8% / .743 |
| **RandomForest** | 94.7% / .990 | 83.8% / .960 | 63.7% / .789 | 66.0% / .795 | 61.8% / .766 |
| **HistGB** | 95.2% / .989 | 86.7% / .961 | 65.1% / .757 | 68.1% / .764 | 66.2% / .761 |
| **SVM_RBF** | 91.5% / .969 | 77.9% / .874 | 64.9% / .611 | 68.1% / .593 | 60.7% / .671 |
| **MLP** | 84.0% / .915 | 66.9% / .790 | 61.3% / .718 | 63.1% / .740 | **69.1% / .794** *(Subj: 71.7% / .828)* |

#### Sakar PD (`756` recordings, `252` subjects)
| Model | `naive_presplit_smote` (BalAcc / AUC) | `naive_row` (BalAcc / AUC) | `subject_wise` (BalAcc / AUC) | `subject_wise` Subject-Agg (BalAcc / AUC) | `subject_wise_weighted` (BalAcc / AUC) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 92.3% / .963 | 78.0% / .875 | 71.0% / .795 | 73.7% / .831 | 71.7% / .794 |
| **RandomForest** | 94.4% / .987 | 77.8% / .940 | 70.7% / .840 | 71.3% / .855 | 72.3% / .844 |
| **HistGB** | 96.1% / .993 | 81.8% / .954 | 73.1% / .877 | 74.8% / .895 | **75.6% / .877** *(Subj: 77.2% / .896)* |
| **SVM_RBF** | 93.6% / .982 | 74.1% / .883 | 70.2% / .805 | 70.7% / .824 | 71.5% / .797 |
| **MLP** | 93.6% / .983 | 77.1% / .887 | 71.3% / .797 | 72.8% / .825 | 73.6% / .808 |

![Leakage Inflation Benchmark](figures/fig1_leakage_inflation.png)

### 4.2 Paired Statistical Tests (10 Seeds, $df = 9$, Holm-Bonferroni Adjusted)

- **Speaker Leakage (`naive_row` minus `subject_wise`)**:
  - **Oxford PD**: Inflated Balanced Accuracy across every classifier—`HistGB` ($+21.65\text{ pp}, 95\%\text{ CI } [19.56, 23.73], t(9) = 23.49, p_{\text{Holm}} < .001, d_z = 7.43$), `RandomForest` ($+20.09\text{ pp}, 95\%\text{ CI } [18.65, 21.53], p_{\text{Holm}} < .001, d_z = 9.99$), `SVM_RBF` ($+13.07\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.68$), `LogReg` ($+9.06\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.58$), and `MLP` ($+5.59\text{ pp}, p_{\text{Holm}} = .004, d_z = 1.44$).
  - **Sakar PD**: Inflated Balanced Accuracy across all models (`HistGB` $+8.71\text{ pp}, 95\%\text{ CI } [7.49, 9.93], d_z = 5.11$; `RandomForest` $+7.09\text{ pp}, d_z = 7.28$; `LogReg` $+7.07\text{ pp}, d_z = 5.30$; `MLP` $+5.86\text{ pp}, d_z = 2.54$; `SVM_RBF` $+3.96\text{ pp}, d_z = 4.35$; all $p_{\text{Holm}} < .001$).
- **Pre-Split SMOTE Leakage (`naive_presplit_smote` minus `subject_wise_smote`)**:
  - **Oxford PD**: Balanced Accuracy inflation of $+16.42\text{ pp}$ (`MLP`) to $+33.17\text{ pp}$ (`RandomForest`, $d_z = 18.09, p_{\text{Holm}} < .001$).
  - **Sakar PD**: Balanced Accuracy inflation of $+20.67\text{ pp}$ (`LogReg`, $d_z = 18.82$) to $+25.52\text{ pp}$ (`SVM_RBF`, $d_z = 15.79$, all $p_{\text{Holm}} < .001$).
- **Balanced Sample Weighting (`subject_wise_weighted` minus `subject_wise`)**:
  - On **Sakar PD**, balanced sample weighting consistently improved Balanced Accuracy across all five models by $+0.67\text{ pp}$ (`LogReg`, $p_{\text{Holm}} = .006$) to $+2.50\text{ pp}$ (`HistGB`, $p_{\text{Holm}} < .001, d_z = 2.68$). On small **Oxford PD** (`8` controls), sample weighting improved `MLP` ($+7.79\text{ pp}, p_{\text{Holm}} = .001, d_z = 1.82$) while slightly lowering `RandomForest` ($-1.96\text{ pp}, p_{\text{Holm}} = .012$) and `LogReg` ($-2.81\text{ pp}, p_{\text{Holm}} = .012$).

### 4.3 Cross-Dataset Transfer (`Oxford ↔ Sakar`, 16 Shared Features)

Under strict `train_only_scaler` evaluation ([`cross_dataset_transfer.csv`](tables/cross_dataset_transfer.csv)):
- **`Oxford → Sakar`**: Every model collapsed to `100.0%` sensitivity and **`0.0%` specificity** (`SubjBalAcc = 50.0%`), although `RandomForest` (`.721`) and `HistGB` (`.705`) preserved moderate ranking AUC.
- **`Sakar → Oxford`**: `RandomForest` reached `68.8%` subject Balanced Accuracy (`62.5%` specificity, `.781` AUC), while `LogReg` attained `.802` AUC (`25.0%` specificity).
- **Root Cause**: Among shared descriptors, `PPE` exhibited an extreme inter-cohort shift ($\text{SMD} = +3.97$; Oxford median `0.194` vs. Sakar median `0.810`), alongside `Shimmer` ($\text{SMD} = +1.13$) and `Jitter_pct` ($\text{SMD} = -1.01$).

![Cross-Dataset Transfer and Distribution Shift](figures/fig5_cross_dataset_shift.png)

---

## 5. Quantitative XAI Audit & Collinearity Remediation

### 5.1 Stability, Faithfulness, and SHAP–LIME Agreement

| Dataset | Model | Raw Fold $\rho$ (Top-5 Jacc.) | Cluster Fold $\rho$ | Family Fold $\rho$ (Top-3 Jacc.) | SHAP AOPC Excess | LIME AOPC Excess | SHAP–LIME $\tau$ (Top-5 Ov.) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Oxford_PD** | `LogReg` | .247 (.294) | .453 | **.640** (.490) | +.3274 | +.2848 | .434 (64.6%) |
| **Oxford_PD** | `RandomForest` | .518 (.440) | .619 | **.714** (.650) | +.0798 | +.0655 | .383 (63.7%) |
| **Oxford_PD** | `HistGB` | .623 (.423) | .417 | .600 (.620) | +.1065 | +.0907 | .421 (70.2%) |
| **Oxford_PD** | `SVM_RBF` | .701 (.458) | .521 | **.754** (.800) | +.1193 | +.0970 | .345 (61.0%) |
| **Oxford_PD** | `MLP` | .402 (.345) | **.561** | .331 (.490) | +.0788 | +.0595 | .275 (49.0%) |
| **Sakar_PD** | `LogReg` | .506 (.044) | .542 | **.832** (.800) | +.3750 | +.0360 | .022 (2.7%) |
| **Sakar_PD** | `RandomForest` | .516 (.268) | .717 | **.802** (1.000) | +.0353 | +.0036 | .010 (5.1%) |
| **Sakar_PD** | `HistGB` | .403 (.312) | .598 | **.915** (.650) | +.1342 | +.0262 | .021 (17.8%) |

### 5.2 Key Diagnostic Findings

1. **Multicollinearity Destroys Raw Feature Ranking Stability**: Because Oxford embeds 5 correlated jitter variants and 6 correlated shimmer variants (`14/22` features $\text{VIF} > 10$), `LogReg` splits weights arbitrarily across redundant columns across folds (`RawRho = .247`, Top-5 Jaccard `.294`). On 753-feature Sakar (`4,441` pairs $|\rho| \ge .90$), Top-5 raw feature Jaccard drops to `.044` (`LogReg`), `.268` (`RandomForest`), and `.312` (`HistGB`).
2. **Grouped Shapley Aggregation Resolves Collinear Drift**: Summing exact Shapley values over physiological acoustic families preserves Shapley additivity while raising cross-fold stability on Sakar to **$\rho = .802\text{–}.915$**, unanimously identifying **`TQWT_Wavelet`**, **`MFCC_Spectral`**, and **`DWT_Wavelet`** across all three audited architectures. On Oxford, **`Nonlinear_F0_Spread`** (`PPE`, `spread1`, `spread2`) and **`Fundamental_Freq`** lead tree/kernel models, while `LogReg` stability increases from `.247` to `.640`.
3. **LIME Fails Faithfulness & Agreement in High-Dimensional Acoustic Space**: As shown in Figure 4, SHAP achieves large probability drops over random deletion on `LogReg` (`+.3274` Oxford, `+.3750` Sakar) and `HistGB` (`+.1065` Oxford, `+.1342` Sakar). LIME matches this trend reasonably on 22-feature Oxford (`+.060–+.285`, $\tau = .275\text{–}.434$), but collapses to near-zero faithfulness (`+.0036–+.0360`) and near-zero SHAP concordance ($\tau = .010\text{–}.022$) on 753-feature Sakar.

![XAI Stability Comparison](figures/fig3_xai_stability_comparison.png)

![Deletion Faithfulness Curves](figures/fig4_faithfulness_deletion_aopc.png)

---

## 6. Limitations & Practical Guidance

1. **Sample Size & Retrospective Scope**: Oxford contains only `32` distinct subjects (`8` healthy controls), creating wide fold-to-fold variance (`1–2` controls per test fold). Both cohorts are cross-sectional tabular feature extracts rather than raw clinical screening audio.
2. **Permutation Background Assumptions**: Deletion faithfulness (`AOPC`) masks standardized features to the training mean (`0.0`), which evaluates marginal feature removal rather than conditional in-manifold imputation.
3. **Actionable Checklist for Future Medical Voice AI Studies**:
   - Always partition repeated-measures recordings by `subject_id` via `StratifiedGroupKFold` and keep scaling/SMOTE strictly inside training folds.
   - Report **Balanced Accuracy, Specificity, MCC, and Brier Score** alongside ROC-AUC, aggregated at the participant level.
   - Audit XAI quantitatively (`fold rank stability`, `deletion faithfulness`, `cross-explainer agreement`) and report **grouped/family-level Shapley attributions** rather than claiming individual correlated jitter/shimmer ranks as clinical discoveries.

---

## References

- Little, M. A. (2007). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74
- Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. https://doi.org/10.1109/TBME.2008.2005954
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. https://doi.org/10.48550/arXiv.1705.07874
- Rettori, L., Rovini, E., Fujita, H., & Cavallo, F. (2026). Explainable Artificial Intelligence for Clinical Trust in Parkinson's Disease: A Scoping Review on Non-Invasive Digital Biomarkers. *WIREs Data Mining and Knowledge Discovery*, 16, e70131. https://doi.org/10.1002/widm.70131
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
- Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2018). *Parkinson's Disease Classification* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MS4X
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953
- Evaluation design, class imbalance, and cross-dataset generalisation in voice-based Parkinson's disease detection: A reproducibility report. (2026). *Intelligence-Based Medicine*. https://doi.org/10.1016/j.ibmed.2026.100499
- A Leakage-Aware Comparative Evaluation of Machine Learning Models for Voice-Based Parkinson's Disease Screening, With External Validation on an Independent Cohort. (2026). *Engineering Reports*. https://doi.org/10.1002/eng2.71113
- Generalization over accuracy: A cross-dataset, explainable, and federated learning framework for Parkinson's disease detection. (2026). *Digital Health*. https://doi.org/10.1177/20552076261467837
