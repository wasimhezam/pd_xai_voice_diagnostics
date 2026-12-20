# Leakage-Free & Collinearity-Aware Explainable AI Benchmark for Voice-Based Parkinson's Disease Diagnostics

**Author**: Wasim Hezam (Department of Computer Science, Taiz University)  
**Repository**: [`wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)  
**Date**: December 2026 (v1.1.0 Multi-Seed XAI & Transfer Calibration Upgrade)

---

## Executive Summary

Machine learning studies on public Parkinson's disease (PD) voice datasets routinely report accuracies above 95% alongside post-hoc SHAP and LIME feature-importance plots. Recent 2026 literature audits warn that descriptive visual plots dominate XAI reporting without formal fidelity checks (Rettori et al., 2026) and that participant leakage inflates predictive performance on repeated-measures voice cohorts (Twala, 2026; Twki et al., 2026).

This end-to-end benchmark extends the leakage audit directly into **multi-seed quantitative Explainable AI (XAI) validity** across both standard UCI voice cohorts—**Oxford PD** (`195` recordings, `32` distinct subject IDs, `22` features) and **Sakar PD** (`756` recordings, `252` distinct subjects, `753` features)—evaluated across 10 benchmark seeds, `K = 5` XAI audit seeds (`42–46`), 5 validation regimes, 5 model families, acoustics-only gender ablation, and 4 cross-dataset transfer scaling regimes:

1. **Leakage Inflation (`10 seeds, df = 9`)**: Recording-level splitting (`StratifiedKFold`) inflates Balanced Accuracy by `+5.59` to `+21.65` percentage points (pp) on Oxford and `+3.96` to `+8.71` pp on Sakar ($p_{\text{Holm}} \le .004$). Applying SMOTE before splitting (`naive_presplit_smote`) inflates Balanced Accuracy by `+16.42` to `+33.17` pp on Oxford and `+20.67` to `+25.52` pp on Sakar ($p_{\text{Holm}} < .001$), manufacturing apparent `94%–96%` accuracy and artificially low calibration error (`ECE = .027`) where strictly leakage-free subject-wise Balanced Accuracy reaches only `61.3%–69.1%` (`ECE = .110–.195`) on Oxford and `70.2%–75.6%` (`ECE = .041–.162`; `77.2%` subject-aggregated with `HistGB`) on Sakar.
2. **Severe Multicollinearity & Raw SHAP Fold Instability (`K = 5` XAI seeds)**: Oxford contains `24` feature pairs with $|\rho| \ge .90$ and `14/22` features with $\text{VIF} > 10$ (up to $1.51 \times 10^7$); Sakar contains `4,441` feature pairs with $|\rho| \ge .90$. Across subject-disjoint folds over 5 seeds, raw feature SHAP rank stability averages only $\rho = .284\text{–}.709$ on Oxford and $\rho = .402\text{–}.619$ on Sakar (`Top-5` Jaccard overlap `.044–.338` on Sakar).
3. **High-Dimensional LIME Collapse & Multi-Metric Faithfulness**: On 22-feature Oxford, LIME shows moderate alignment with SHAP ($\tau = .338\text{–}.424$) and positive deletion faithfulness ($\text{AOPC}_{\text{excess}} = +.065\text{ to }+.274$). On 753-feature Sakar, LIME collapses to near-random deletion/insertion faithfulness ($\text{AOPC}_{\text{excess}} = +.005\text{ to }+.026$) and near-zero agreement with SHAP ($\tau = .011\text{–}.026$, Top-5 overlap `1.9%–17.0%`), whereas SHAP maintains positive Deletion (`+.034–+.370`), Median-Mask Deletion (`+.029–+.391`), Insertion (`+.031–+.204`), and Grouped Family Deletion (`+.091–+.274`) excess AOPC across all 5 architectures.
4. **Collinearity-Aware Grouped Shapley Remediation**: Aggregating Shapley attributions across established physiological vocal families improves cross-fold stability on Sakar from $\rho = .402\text{–}.619$ (raw) to **$\rho = .857\text{–}.924$** across all five models (**$p_{\text{Holm}} \le 2.1 \times 10^{-5}$**, Cohen's $d_z = 11.05\text{–}26.11$; `Top-3` family Jaccard `1.000` on `RandomForest` and `MLP`), and raises `LogReg` and `RandomForest` stability on Oxford from `.284 / .517` to **`.573 / .705`** ($p_{\text{Holm}} = .024 / .008$).
5. **Demographic Confounder Control & Transfer Recovery**: Excluding Sakar's `gender` indicator (`753` $\rightarrow$ `752` acoustics-only predictors) leaves `HistGB` (`SubjBalAcc = 74.8%` vs. `74.7%`, `SubjAUC = .895`), `LogReg`, `RandomForest`, and `SVM_RBF` unchanged (`MLP` improves `.825` $\rightarrow$ `.840` AUC), ruling out demographic gender leakage as the primary driver. Under cross-dataset shift (`Oxford ↔ Sakar`), strict train-only OOF Youden-$J$ calibration lifts `Sakar → Oxford` `LogReg` subject Balanced Accuracy from `62.5%` to `75.0%` (`75.0%` specificity), whereas `quantile_transductive_scaler` reaches `75.0%` default subject Balanced Accuracy (`.833` AUC).

---

## 1. Background & Methodological Context

Rettori et al. (2026) surveyed 36 XAI studies on non-invasive PD digital biomarkers (2021–2025) and reported that nearly half offered only descriptive visual inspection of SHAP or LIME charts, only six applied quantitative XAI evaluations, and formal explanation fidelity testing was absent. Simultaneously, 2026 reproducibility studies documented that naive row-level cross-validation on repeated-measures voice datasets rewards speaker memorization rather than disease generalization, and demonstrated asymmetric cross-dataset collapse between Oxford and Sakar (Twala, 2026; Twki et al., 2026; Ahammad, 2026).

This benchmark addresses four operational gaps across all five model architectures in open-source code:
1. How strongly **recording-level splitting** and **pre-split SMOTE** inflate Balanced Accuracy, ROC-AUC, and Expected Calibration Error (`ECE`) relative to in-fold SMOTE and sample-weighted subject-wise CV (with subject-level paired inference).
2. How consistently **collinearity** and **high dimensionality** degrade **multi-seed SHAP fold stability**, **SHAP–LIME instance-level agreement**, **Deletion / Median-Mask / Insertion / Grouped Faithfulness (AOPC)**, and **Adebayo et al. (2018) label-randomization sanity checks**.
3. Whether **domain-grouped Shapley aggregation** yields statistically significant stability gains across all 5 model families under Holm–Bonferroni correction.
4. Whether **gender confounder removal** affects Sakar accuracy, and how far **robust / quantile scaling** plus **in-fold OOF Youden-$J$ cutoff calibration** recover cross-cohort specificity.

---

## 2. Datasets & Preprocessing Audit

All raw CSV SHA-256 checksums are verified in [`datasets.py`](../src/data_preprocessing/datasets.py) and documented in [`data/README.md`](../data/README.md):

| Cohort | Dataset Reference | Recordings | Unique Subjects | Class Balance (Subjects) | Predictors | Collinear Pairs ($\|\rho\| \ge .90$) |
|---|---|---:|---:|---|---:|---:|
| **Oxford PD** | Little et al. (2009); UCI `10.24432/C59C74` | 195 | **32** *(24 PD / 8 HC)* | 75.0% PD | 22 | 24 (`14/22` $\text{VIF} > 10$) |
| **Sakar PD** | Sakar et al. (2019); UCI `10.24432/C5MS4X` | 756 | **252** *(188 PD / 64 HC)* | 74.6% PD | 753 *(752 acoustics)* | 4,441 |

**Empirical Schema Audit**: Although `parkinsons.names` describes 31 individuals (23 PD, 8 healthy), parsing the `phon_R01_Sxx` participant identifier in `parkinsons.data` yields **`32` distinct subject identifiers** (`24` PD, `8` HC, 6–7 recordings per speaker), consistent with Twala (2026). Both raw datasets contain zero missing values.

![Collinearity Clusters Heatmap](figures/fig2_collinearity_clusters.png)

---

## 3. Experimental Design, Leakage Guards & CI

Automated tests in [`tests/test_leakage_guards.py`](../tests/test_leakage_guards.py) and [`tests/test_xai_and_stats.py`](../tests/test_xai_and_stats.py) (`11` unit tests verified in GitHub Actions CI) enforce zero subject overlap across train/test folds and invariance of scaling/resampling/baseline imputation to held-out test values. Five model families—`LogReg`, `RandomForest`, `HistGB` (`max_features=0.3`, `l2_regularization=1.0`), `SVM_RBF` (`CalibratedClassifierCV`), and `MLP` (`early_stopping=True`)—were benchmarked across **10 seeds (`42..51`)** and 5-fold CV under five regimes:

1. `naive_presplit_smote`: Applies `SMOTE` (Chawla et al., 2002) to the full dataset before `StratifiedKFold` (simulating double leakage).
2. `naive_row`: Applies `StratifiedKFold` on individual recordings (speaker leakage).
3. `subject_wise`: Strict `StratifiedGroupKFold` grouped by participant ID with train-only `StandardScaler`.
4. `subject_wise_smote`: Strict `StratifiedGroupKFold` with `SMOTE` restricted to each training fold via `imblearn.pipeline.Pipeline`.
5. `subject_wise_weighted`: Strict `StratifiedGroupKFold` with balanced inverse-frequency sample weights during fitting.

In addition, Sakar was re-benchmarked across 10 seeds under `subject_wise` with `drop_gender=True` (`752` pure acoustic features). Cross-dataset transfer (`Oxford ↔ Sakar`) aligned the 16 shared acoustic descriptors ([`shared_16_features_metadata.csv`](../data/processed/shared_16_features_metadata.csv)) across four scaling regimes (`train_only_scaler`, `robust_train_only_scaler`, `per_cohort_transductive_scaler`, `quantile_transductive_scaler`) and compared default `0.50` thresholds against strictly train-only in-fold OOF `Youden-J` threshold calibration.

---

## 4. Predictive Benchmark Results

### 4.1 Within-Dataset Performance & Calibration (10-Seed Means)

Full tabular summaries (including standard deviations, sensitivity, specificity, PR-AUC, F1, MCC, Brier, and 10-bin ECE) are archived in [`oxford_within_summary.csv`](tables/oxford_within_summary.csv) and [`sakar_within_summary.csv`](tables/sakar_within_summary.csv).

#### Oxford PD (`195` recordings, `32` subjects)
| Model | `naive_presplit_smote` (BalAcc / AUC / ECE) | `naive_row` (BalAcc / AUC / ECE) | `subject_wise` (BalAcc / AUC / ECE) | `subject_wise` Subject-Agg (BalAcc / AUC / ECE) | `subject_wise_weighted` (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 82.9% / .927 / .064 | 76.7% / .889 / .083 | 67.6% / .741 / .172 | 71.2% / .728 / .166 | 64.8% / .743 / .211 |
| **RandomForest** | 94.7% / .990 / .076 | 83.8% / .960 / .061 | 63.7% / .789 / .110 | 66.0% / .795 / .133 | 61.8% / .766 / .123 |
| **HistGB** | 95.2% / .989 / .027 | 86.7% / .961 / .045 | 65.1% / .757 / .157 | 68.1% / .764 / .166 | 66.2% / .761 / .158 |
| **SVM_RBF** | 91.5% / .969 / .043 | 77.9% / .874 / .053 | 64.9% / .611 / .134 | 68.1% / .593 / .165 | 60.7% / .671 / .232 |
| **MLP** | 84.0% / .915 / .112 | 66.9% / .790 / .157 | 61.3% / .718 / .152 | 63.1% / .740 / .181 | **69.1% / .794 / .195** *(Subj: 71.7% / .828)* |

#### Sakar PD (`756` recordings, `252` subjects)
| Model | `naive_presplit_smote` (BalAcc / AUC / ECE) | `naive_row` (BalAcc / AUC / ECE) | `subject_wise` (BalAcc / AUC / ECE) | `subject_wise` Subject-Agg (BalAcc / AUC / ECE) | `subject_wise_weighted` (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 92.3% / .963 / .055 | 78.0% / .875 / .113 | 71.0% / .795 / .162 | 73.7% / .831 / .103 | 71.7% / .794 / .171 |
| **RandomForest** | 94.4% / .987 / .132 | 77.8% / .940 / .095 | 70.7% / .840 / .048 | 71.3% / .855 / .071 | 72.3% / .844 / .072 |
| **HistGB** | 96.1% / .993 / .027 | 81.8% / .954 / .052 | 73.1% / .877 / .085 | 74.8% / .895 / .083 | **75.6% / .877 / .072** *(Subj: 77.2% / .896)* |
| **SVM_RBF** | 93.6% / .982 / .029 | 74.1% / .883 / .041 | 70.2% / .805 / .041 | 70.7% / .824 / .049 | 71.5% / .797 / .176 |
| **MLP** | 93.6% / .983 / .024 | 77.1% / .887 / .044 | 71.3% / .797 / .087 | 72.8% / .825 / .071 | 73.6% / .808 / .114 |

![Leakage Inflation Benchmark](figures/fig1_leakage_inflation.png)

### 4.2 Paired Statistical Tests & Sakar Gender Ablation (10 Seeds, $df = 9$, Holm–Bonferroni Adjusted)

- **Speaker Leakage (`naive_row` minus `subject_wise`)**:
  - **Oxford PD**: Inflated Balanced Accuracy across every classifier—`HistGB` ($+21.65\text{ pp}, 95\%\text{ CI } [19.56, 23.73], p_{\text{Holm}} < .001, d_z = 7.43$), `RandomForest` ($+20.09\text{ pp}, 95\%\text{ CI } [18.65, 21.53], p_{\text{Holm}} < .001, d_z = 9.99$), `SVM_RBF` ($+13.07\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.68$), `LogReg` ($+9.06\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.58$), and `MLP` ($+5.59\text{ pp}, p_{\text{Holm}} = .004, d_z = 1.44$).
  - **Sakar PD**: Inflated Balanced Accuracy across all models (`HistGB` $+8.71\text{ pp}, 95\%\text{ CI } [7.49, 9.93], d_z = 5.11$; `RandomForest` $+7.09\text{ pp}, d_z = 7.28$; `LogReg` $+7.07\text{ pp}, d_z = 5.30$; `MLP` $+5.86\text{ pp}, d_z = 2.54$; `SVM_RBF` $+3.96\text{ pp}, d_z = 4.35$; all $p_{\text{Holm}} < .001$).
- **Pre-Split SMOTE Leakage (`naive_presplit_smote` minus `subject_wise_smote`)**:
  - **Oxford PD**: Balanced Accuracy inflation of $+16.42\text{ pp}$ (`MLP`) to $+33.17\text{ pp}$ (`RandomForest`, $d_z = 18.09, p_{\text{Holm}} < .001$).
  - **Sakar PD**: Balanced Accuracy inflation of $+20.67\text{ pp}$ (`LogReg`, $d_z = 18.82$) to $+25.52\text{ pp}$ (`SVM_RBF`, $d_z = 15.79$, all $p_{\text{Holm}} < .001$).
- **Subject-Aggregated Resampling (`subject_wise_weighted` minus `subject_wise`)**:
  - At the **subject level** on Sakar (`paired_tests_subject`), balanced weighting significantly improved `SVM_RBF` ($+3.75\text{ pp}, p_{\text{Holm}} < .001$), `MLP` ($+2.42\text{ pp}, p_{\text{Holm}} = .023$), and `HistGB` ($+2.37\text{ pp}, p_{\text{Holm}} = .023$), while in-fold SMOTE improved subject-level `HistGB` ($+2.23\text{ pp}, p_{\text{Holm}} = .010$). On small Oxford (`8` controls), sample weighting helped `MLP` AUC ($+0.088, p_{\text{Holm}} = .004$) while lowering `LogReg` (`-5.83 pp`, $p_{\text{Holm}} < .001$) and `SVM_RBF` (`-9.38 pp`, $p_{\text{Holm}} = .008$) default-threshold Balanced Accuracy.
- **Sakar Gender Confounder Ablation ([`sakar_gender_ablation.csv`](tables/sakar_gender_ablation.csv))**:
  - Dropping the `gender` predictor (`753` $\rightarrow$ `752` pure acoustic features) under `subject_wise` CV leaves top discrimination intact: `HistGB` stays virtually identical (`SubjBalAcc = 74.8%` vs. `74.7%`, `SubjAUC = .895` vs. `.895`, `SubjECE = .083` vs. `.082`), `RandomForest` changes from `71.3%` to `71.4%` (`SubjAUC = .855`), `LogReg` from `73.7%` to `73.6%` (`SubjAUC = .831`), and `MLP` rises slightly (`72.8%` $\rightarrow$ `74.4%`, `SubjAUC = .825` $\rightarrow$ `.840`). Thus, gender confounding does not explain Sakar's predictive signal.

### 4.3 Cross-Dataset Transfer & Cutoff Recovery (`Oxford ↔ Sakar`, 16 Shared Features)

Full results across all 4 scaling modes, ECE calibration, and OOF Youden-$J$ recovery are saved in [`cross_dataset_transfer.csv`](tables/cross_dataset_transfer.csv):

- **`Oxford → Sakar`**: Under strict `train_only_scaler` and `robust_train_only_scaler`, models retain moderate ranking AUC (`RandomForest` `.721` / `.722`, `HistGB` `.705` / `.705`, `MLP` `.662` / `.673` subject AUC), yet collapse at `0.50` (`100.0%` sensitivity, **`0.0%` specificity**, `SubjBalAcc = 50.0%`). Because `PPE` shifts by $\text{SMD} = +3.97$ (alongside `Shimmer` $\text{SMD} = +1.13$ and `Jitter_pct` $\text{SMD} = -1.01$), a source-cohort Youden threshold offers minimal relief (`RandomForest` reaches `54.0%` subject BalAcc), whereas transductive target normalization plus OOF thresholding partially recovers class balance (`RandomForest per_cohort` Youden `59.4%` BalAcc, `87.5%` Spec; `MLP quantile` Youden `61.8%` BalAcc, `42.2%` Spec, `.682` AUC).
- **`Sakar → Oxford`**: Under strict `train_only_scaler`, `LogReg` (`SubjAUC = .802`, `ECE = .092`), `MLP` (`.792`), `RandomForest` (`.781`), and `HistGB` (`.755`) transfer cleanly, and **in-fold OOF Youden-$J$ threshold recovery** boosts `LogReg` from `62.5%` to **`75.0%`** subject Balanced Accuracy (`75.0%` specificity, `MCC = .447`) and `MLP` from `50.0%` to `60.4%`. With `quantile_transductive_scaler`, `LogReg` reaches `75.0%` default subject Balanced Accuracy (`87.5%` Acc, `50.0%` specificity, `.833` AUC) and `MLP` reaches `.875` subject AUC (`70.8%` Youden BalAcc).

![Cross-Dataset Transfer and Distribution Shift](figures/fig5_cross_dataset_shift.png)

---

## 5. Multi-Seed Quantitative XAI Audit & Collinearity Remediation

### 5.1 Multi-Seed Stability, Faithfulness & Randomization Sanity (`K = 5` Seeds `42–46`, All 5 Models)

All multi-seed summaries (`mean ± SD`), Holm–Bonferroni paired tests, and Adebayo randomization controls are committed in [`xai_audit_summary.csv`](tables/xai_audit_summary.csv) and [`xai_paired_tests.csv`](tables/xai_paired_tests.csv):

| Dataset | Model | Raw $\rho$ (Mean±SD) | Cluster $\rho$ | Family $\rho$ (Mean±SD, Jacc.) | Del / MedDel / Ins / GrpDel AOPC | LIME Del ($\tau$, Top-5) | Sanity: Trained vs. RandSHAP ($\rho$) |
|---|---|---:|---:|---:|---|---|---|
| **Oxford** | `LogReg` | .284±.070 | .377 | **.573±.147** (.568) * | `+.320 / +.315 / +.170 / +.190` | `+.274` (.424, 64.3%) | `+.478` vs. `-.068` (.590) |
| **Oxford** | `RandomForest` | .517±.028 | .678 * | **.705±.073** (.644) ** | `+.082 / +.091 / +.085 / +.078` | `+.065` (.389, 63.5%) | `+.039` vs. `+.024` (.107) |
| **Oxford** | `HistGB` | .620±.031 | .568 | .642±.092 (.590) | `+.115 / +.128 / +.086 / +.058` | `+.096` (.417, 69.1%) | `+.044` vs. `+.012` (.298) |
| **Oxford** | `SVM_RBF` | .709±.045 | .493 | .689±.143 (.780) | `+.116 / +.115 / +.088 / +.090` | `+.099` (.337, 60.3%) | `+.094` vs. `-.012` (.018) |
| **Oxford** | `MLP` | .611±.143 | .637 | .674±.212 (.698) | `+.095 / +.093 / +.087 / +.059` | `+.075` (.338, 57.7%) | `+.098` vs. `+.100` (.957) |
| **Sakar** | `LogReg` | .514±.015 | .571 ** | **.857±.027** (.700) *** | `+.370 / +.391 / +.163 / +.274` | `+.021` (.020, 2.3%) | `+.424` vs. `-.0001` (.385) |
| **Sakar** | `RandomForest` | .534±.020 | .728 | **.864±.049** (1.00) *** | `+.034 / +.029 / +.031 / +.091` | `+.005` (.015, 4.9%) | `+.041` vs. `-.0002` (-.174) |
| **Sakar** | `HistGB` | .402±.016 | .576 | **.891±.026** (.850) *** | `+.141 / +.151 / +.037 / +.109` | `+.026` (.020, 17.0%) | `+.155` vs. `-.0026` (.126) |
| **Sakar** | `SVM_RBF` | .619±.044 | .651 | **.924±.044** (.960) *** | `+.047 / +.051 / +.038 / +.093` | `+.007` (.026, 3.9%) | `+.047` vs. `-.0155` (.510) |
| **Sakar** | `MLP` | .485±.043 | .590 * | **.882±.034** (1.00) *** | `+.126 / +.133 / +.204 / +.207` | `+.008` (.011, 1.9%) | `+.073` vs. `+.040` (.550) |

> Note: Significance stars mark Holm–Bonferroni adjusted superiority over raw feature stability across $K = 5$ XAI seeds (\* $p_{\text{Holm}} < .05$, \*\* $p_{\text{Holm}} < .01$, \*\*\* $p_{\text{Holm}} \le 2.1 \times 10^{-5}$).

### 5.2 Key Diagnostic Findings

1. **Multicollinearity Destroys Raw Feature Stability**: Because Oxford embeds 5 correlated jitter and 6 correlated shimmer variants (`14/22` $\text{VIF} > 10$), `LogReg` splits weights arbitrarily across folds (`RawRho = .284 ± .070`). On 753-feature Sakar (`4,441` collinear pairs), Top-5 raw feature Jaccard drops to `.044` (`MLP`), `.049` (`SVM_RBF`), and `.092` (`LogReg`).
2. **Grouped Shapley Remediation Is Statistically Decisive in High-Dimensional Acoustics**: Summing exact Shapley values within physiological families preserves Shapley additivity while raising Sakar stability across **all five architectures** (`LogReg` $+.343$, $d_z = 16.15$; `RandomForest` $+.330$, $d_z = 11.05$; `HistGB` $+.490$, $d_z = 26.11$; `SVM_RBF` $+.304$, $d_z = 18.43$; `MLP` $+.397$, $d_z = 12.29$; all $p_{\text{Holm}} \le 2.1 \times 10^{-5}$), consistently selecting **`TQWT_Wavelet`**, **`MFCC_Spectral`**, and **`DWT_Wavelet`**.
3. **LIME Collapses on 753 Features While Multi-Metric SHAP Faithfulness Holds**: On Sakar, LIME drops to near-zero faithfulness (`Del AOPC = +.005–+.026`, `Ins AOPC = +.008–+.026`) and near-zero SHAP concordance ($\tau = .011\text{–}.026$). Conversely, SHAP achieves consistent positive excess across standard `0.0` Deletion, Median-Mask Deletion, Insertion AOPC (`+.163` `LogReg`, `+.204` `MLP`), and Grouped Family Deletion (`+.207` `MLP`, `+.274` `LogReg`).
4. **Adebayo Label-Randomization Sanity Check Exposes Model-Specific Sensitivity**: Evaluating randomized-label SHAP on trained models yields near-zero/negative excess AOPC across all core Sakar models (`LogReg` `+.424 → -.0001`, `HistGB` `+.155 → -.0026`, `RandomForest` `+.041 → -.0002`, `SVM_RBF` `+.047 → -.0155`) and Oxford `LogReg` / `SVM_RBF` / `HistGB`. By contrast, neural `Oxford MLP` retains nearly identical AOPC (`+.098` vs. `+.100`, rank $\rho = .957$) under small-$N$ ($n \approx 150$) correlated inputs, demonstrating why neural post-hoc saliency requires explicit sanity testing rather than visual trust.

![XAI Stability Comparison](figures/fig3_xai_stability_comparison.png)

![Deletion Faithfulness Curves](figures/fig4_faithfulness_deletion_aopc.png)

![Faithfulness, Sanity Control, and Gender Ablation](figures/fig6_faithfulness_sanity_and_gender.png)

---

## 6. Limitations & Actionable Standards

1. **Cohort Size**: Oxford contains only `32` unique subjects (`8` controls), causing wider fold-to-fold variance (`1–2` controls per test fold) and limiting statistical power for small-$K$ XAI tests compared to 252-subject Sakar.
2. **Marginal Perturbation**: Deletion and Insertion AOPC use training-mean (`0.0`) or training-median perturbation on standardized features; conditional in-manifold imputation remains a complementary extension.
3. **Recommended Checklist**:
   - Partition repeated-measures voice data strictly by `subject_id` via `StratifiedGroupKFold`, keeping all scalers, SMOTE, and threshold selectors (`Youden-J`) inside training folds.
   - Report **Balanced Accuracy, Specificity, MCC, Brier, and ECE** aggregated at the **subject level**.
   - Quantify **multi-seed fold stability, Deletion/Insertion/Grouped AOPC, cross-explainer agreement, and randomization sanity checks** before reporting **physiological-family grouped Shapley attributions** rather than cherry-picking individual correlated jitter/shimmer ranks.

---

## References

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems (NeurIPS)*. https://doi.org/10.48550/arXiv.1810.03292
- Ahammad, I. (2026). Generalization over accuracy: A cross-dataset, explainable, and federated learning framework for Parkinson's disease detection. *DIGITAL HEALTH*, 12, 20552076261467837. https://doi.org/10.1177/20552076261467837
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953
- Little, M. A. (2007). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74
- Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. https://doi.org/10.1109/TBME.2008.2005954
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. https://doi.org/10.48550/arXiv.1705.07874
- Rettori, L., Rovini, E., Fujita, H., & Cavallo, F. (2026). Explainable Artificial Intelligence for Clinical Trust in Parkinson's Disease: A Scoping Review on Non-Invasive Digital Biomarkers. *WIREs Data Mining and Knowledge Discovery*, 16, e70131. https://doi.org/10.1002/widm.70131
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
- Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2018). *Parkinson's Disease Classification* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MS4X
- Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. *Applied Soft Computing*, 74, 255–263. https://doi.org/10.1016/j.asoc.2018.10.022
- Twala, B. (2026). Evaluation design, class imbalance, and cross-dataset generalisation in voice-based Parkinson's disease detection: A reproducibility report. *Intelligence-Based Medicine*, 16, 100499. https://doi.org/10.1016/j.ibmed.2026.100499
- Twki, S. M., Fahim, M. R. I., & Masum, H. M. (2026). A Leakage-Aware Comparative Evaluation of Machine Learning Models for Voice-Based Parkinson's Disease Screening, With External Validation on an Independent Cohort. *Engineering Reports*, 8, e71113. https://doi.org/10.1002/eng2.71113
