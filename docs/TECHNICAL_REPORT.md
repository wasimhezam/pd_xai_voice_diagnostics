# Leakage-Free and Collinearity-Aware Explainable Artificial Intelligence for Voice-Based Parkinson's Disease Diagnostics

**Author:** Wasim Hezam  
**Affiliation:** Department of Computer Science, Taiz University, Taiz, Yemen  
**Source Repository:** [`wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)  
**Version / Date:** Manuscript Report v1.1.0 (December 2026)

---

## Abstract

Machine learning studies on public Parkinson's disease (PD) voice datasets routinely report accuracies above 95% alongside post-hoc SHAP and LIME feature-importance rankings. Recent audits question both halves of that pipeline: participant leakage across repeated vocalizations inflates predictive discrimination, and visual explanation charts are rarely evaluated for stability, faithfulness, or randomization sensitivity. We present an open, reproducible benchmark quantifying leakage distortion, calibration drift, domain shift, demographic confounding, and multi-seed Explainable Artificial Intelligence (XAI) validity across the two canonical UCI PD voice cohorts—**Oxford PD** (`195` recordings, `32` distinct subject identifiers, `22` features) and **Sakar PD** (`756` recordings, `252` distinct subjects, `753` features)—spanning `10` random seeds, `5` validation regimes, `5` classifier families (`LogReg`, `RandomForest`, `HistGB`, `SVM_RBF`, `MLP`), and `K = 5` XAI audit seeds. Subject-disjoint splitting (`StratifiedGroupKFold`) eliminates `+5.59` to `+21.65` percentage points (pp) of speaker-leakage inflation on Oxford and `+3.96` to `+8.71` pp on Sakar ($p_{\text{Holm}} \le .004$), while exposing up to `+33.17` pp of pre-split SMOTE inflation and masked calibration degradation (Oxford `HistGB` Expected Calibration Error rises from `.027` to `.157`). Removing Sakar's binary `gender` variable (`752` pure acoustic features) leaves subject-level `HistGB` discrimination unchanged (`74.8%` vs. `74.7%` Balanced Accuracy, `.895` ROC-AUC), ruling out demographic gender shortcutting. Under cross-dataset transfer, extreme inter-cohort feature shift (`PPE` standardized mean difference $+3.97$) breaks fixed `0.50` cutoffs from Oxford to Sakar (`0.0%` specificity), whereas in-fold Youden-$J$ threshold recovery lifts `Sakar → Oxford` `LogReg` subject Balanced Accuracy from `62.5%` to `75.0%`. Severe collinearity (`24` Oxford pairs and `4,441` Sakar pairs with $|\rho| \ge .90$) renders raw SHAP feature rankings unstable across folds (`ρ = .284–.709` on Oxford; `.402–.619` on Sakar) and collapses LIME on `753` features (`τ = .011–.026`; deletion excess AOPC `+.005–+.026`). Exploiting Shapley additivity via physiological vocal families raises Sakar fold stability across all five architectures to `ρ = .857–.924` ($p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$), while Adebayo label-randomization controls catch feature-variance invariance in small-sample `Oxford MLP` (`ρ = .957`). We recommend strict participant-disjoint evaluation, family-level Shapley reporting, and mandatory faithfulness and randomization checks in clinical voice AI.

**Keywords:** Parkinson's disease; dysphonia; Explainable AI; SHAP; LIME; data leakage; multicollinearity; cross-dataset transfer; calibration

---

## 1. Introduction

Automated voice screening has attracted sustained interest as a low-cost digital biomarker for Parkinson's disease (PD), built largely around two benchmark tabular corpora from the UCI Machine Learning Repository: the **Oxford PD** collection (Little, 2007; Little et al., 2009) and the **Sakar PD** classification dataset (Sakar et al., 2018; Sakar et al., 2019). Hundreds of published classifiers report accuracies exceeding 95% on these cohorts and display single-split SHAP or LIME bar charts naming specific jitter, shimmer, or wavelet coefficients as diagnostic discoveries.

Two empirical critiques have challenged this consensus. In a scoping review of 36 XAI studies on non-invasive PD biomarkers published between 2021 and 2025, Rettori et al. (2026) found that nearly half stopped at descriptive inspection of attribution plots, only six conducted any quantitative XAI assessment, and none formally verified explanation fidelity. Parallel reproducibility audits demonstrated that recording-level cross-validation across repeated vocalizations allows models to memorize individual speakers rather than PD pathology, while cross-cohort transfer collapses asymmetric generalization (Twala, 2026; Twki et al., 2026; Ahammad, 2026).

Predictive leakage alone tells only half the story. Voice acoustic suites extract mathematically overlapping perturbations—multiple linear scalings of period jitter, amplitude shimmer, and multi-resolution tunable $Q$-factor wavelet transforms (TQWT)—that share near-unit rank correlation. Under extreme collinearity, tree and linear classifiers split importance weight arbitrarily across redundant columns from fold to fold, creating unstable explanations even when classification accuracy stays constant. Whether post-hoc explainers remain faithful to model predictions in `753`-dimensional acoustic spaces, whether randomized labels collapse their causal attributions as required by saliency sanity criteria (Adebayo et al., 2018), and whether domain-grouped Shapley summation stabilizes rankings across diverse model families remain largely unquantified in executable benchmarks.

We address these four problems together in a single, continuously tested framework. First, we quantify how recording-level splitting and pre-split synthetic minority over-sampling (SMOTE; Chawla et al., 2002) distort Balanced Accuracy, ROC-AUC, and probability calibration (`ECE`) across `10` random seeds and `5` architectures, evaluated at both recording and subject-aggregated levels. Second, we isolate the role of demographic `gender` confounding on Sakar and evaluate `train-only`, `RobustScaler`, `per-cohort`, and `quantile` normalization alongside strictly out-of-fold Youden-$J$ threshold recovery during bidirectional transfer. Third, we conduct a `K = 5`-seed multi-metric XAI audit measuring fold rank stability, SHAP–LIME agreement, Deletion, Median-Mask Deletion, Insertion, and Grouped-Family Deletion Area Over the Perturbation Curve (AOPC), alongside label-randomization sanity controls. Fourth, we test whether aggregating Shapley values across physiological vocal families resolves collinear drift without breaking explanation additivity.

---

## 2. Materials and Methods

### 2.1 Cohorts, Checksums, and Subject-Identifier Verification

All experiments operated directly on verified raw files whose SHA-256 digests are enforced automatically before every benchmark run and unit-test suite execution (see [`data/README.md`](../data/README.md) and [`src/data_preprocessing/datasets.py`](../src/data_preprocessing/datasets.py)). Both corpora contain zero missing entries and summarize multiple sustained vowel phonations recorded per participant (**Table 1**).

**Table 1.** *Dataset audit and collinearity summary for the Oxford PD and Sakar PD cohorts.*

| Cohort | Primary Reference & UCI DOI | Recordings ($N$) | Verified Unique Subjects (PD / HC) | PD Share (Subjects) | Predictors ($p$) | Collinear Pairs ($\|\rho\| \ge .90$) | Hierarchical Clusters |
|---|---|---:|---|---:|---:|---:|---:|
| **Oxford PD** | Little et al. (2009); `10.24432/C59C74` | 195 | **32** (24 PD / 8 HC) | 75.0% | 22 | 24 (14/22 VIF $>$ 10) | 10 |
| **Sakar PD** | Sakar et al. (2019); `10.24432/C5MS4X` | 756 | **252** (188 PD / 64 HC) | 74.6% | 753 *(752 acoustic)* | 4,441 | 294 |

Direct parsing of `parkinsons.data` resolved an important metadata discrepancy. Although the companion documentation (`parkinsons.names`) describes `31` subjects (`23` with PD and `8` healthy controls), parsing the `phon_R01_Sxx` token in the `name` field extracts **`32` distinct subject identifiers** (`24` PD contributing `147` recordings; `8` healthy controls contributing `48` recordings; `6–7` phonations per speaker), matching the independent audit by Twala (2026). All subject-disjoint splits grouped strictly on those `32` verified identifiers. Sakar contains `756` recordings from `252` unique subject `id`s (`3` recordings each; `188` PD, `64` healthy controls) across `753` features: one binary `gender` indicator (`0/1`) plus `752` acoustic variables spanning baseline perturbation, intensity, formants, bandwidth, vocal-fold stability, MFCC, discrete wavelet transform (DWT), and TQWT families.

### 2.2 Multicollinearity Diagnostics and Physiological Feature Grouping

We assessed predictor redundancy on standardized training matrices via pairwise Spearman rank correlation ($|\rho| \ge .90$) and Variance Inflation Factors ($\text{VIF}$) on the `22`-feature Oxford space. To aggregate redundant predictors in two complementary ways, we constructed: (a) empirical correlation clusters via Ward/average-linkage hierarchical clustering over distance matrices $d_{ij} = 1 - |\rho_{ij}|$ cut at distance threshold `0.25` ([`src/data_preprocessing/collinearity.py`](../src/data_preprocessing/collinearity.py)), and (b) domain-driven physiological vocal families ([`src/xai_analysis/grouped_shap.py`](../src/xai_analysis/grouped_shap.py)).

On Oxford, predictors partitioned cleanly into five physiological families: `Fundamental_Freq` (`MDVP:Fo`, `Fhi`, `Flo`), `Jitter_Perturbation` (`5` descriptors), `Shimmer_Perturbation` (`6` descriptors), `Harmonicity_Noise` (`NHR`, `HNR`), and `Nonlinear_Complexity` / `Nonlinear_F0_Spread` (`RPDE`, `DFA`, `D2`, `spread1`, `spread2`, `PPE`). On Sakar, predictors mapped directly onto their standardized acoustic extraction blocks (`Demographics`, `Jitter_Perturbation`, `Shimmer_Perturbation`, `Harmonicity_Noise_VocalFold`, `Nonlinear_F0_Pulse`, `Intensity_Formant_Glottal`, `MFCC_Spectral`, `DWT_Wavelet`, `TQWT_Wavelet`). Because exact Shapley values satisfy local efficiency and additivity ($\sum_{j \in G} \phi_j = \Phi_G$), summing raw attributions within each cluster or physiological family yields exact group-level attributions without retraining or altering model predictions.

### 2.3 Validation Regimes and Leakage Guards

We evaluated five cross-validation regimes over `5` folds repeated across `10` random seeds (`42–51`) in [`src/models/benchmark.py`](../src/models/benchmark.py):

1. `naive_presplit_smote`: Applies `SMOTE` across the entire cohort prior to `StratifiedKFold`, leaking both synthetic nearest-neighbor geometry and speaker identity across training and validation sets.
2. `naive_row`: Runs `StratifiedKFold` directly on recording rows without grouping, leaking speaker identity across folds.
3. `subject_wise`: Runs `StratifiedGroupKFold` grouped strictly by `subject_id`, with `StandardScaler` fit inside each training fold.
4. `subject_wise_smote`: Runs `StratifiedGroupKFold` with `SMOTE` confined strictly to each training fold via `imblearn.pipeline.Pipeline`.
5. `subject_wise_weighted`: Runs `StratifiedGroupKFold` with balanced inverse-frequency `sample_weight` during estimator fitting.

Automated pytest leakage guards verify zero participant overlap in `StratifiedGroupKFold` and confirm that perturbing held-out test inputs leaves training-fold scalers, SMOTE synthetic states, and baseline masking vectors strictly invariant ([`tests/test_leakage_guards.py`](../tests/test_leakage_guards.py)). To inspect probability predictions at the clinical unit of inference, subject-disjoint regimes report both recording-level metrics and **subject-aggregated probabilities** averaged per held-out participant before thresholding.

### 2.4 Models, Calibration Metrics, and Cross-Dataset Transfer

Every regime trained five diverse architectures representing linear, bagging, gradient-boosted, kernel, and neural models: regularized `LogisticRegression` (`C = 1.0`, `max_iter = 2000`), `RandomForestClassifier` (`300` trees), `HistGradientBoostingClassifier` (`max_features = 0.3`, `l2_regularization = 1.0`, `max_depth = 5`), `SVC` with RBF kernel calibrated via isotonic/sigmoid internal CV (`CalibratedClassifierCV`), and `MLPClassifier` (`early_stopping = True`, L2 penalty `1e-2`). Performance summaries track Accuracy, Balanced Accuracy, Sensitivity, Specificity, ROC-AUC, PR-AUC, F1, Matthews Correlation Coefficient (`MCC`), Brier Score, and uniform 10-bin Expected Calibration Error (`ECE`).

To evaluate whether Sakar's accuracy depends on demographic confounding, we re-ran the full `10`-seed `subject_wise` benchmark with `gender` removed (`752` pure acoustic features). For cross-cohort transfer (`Oxford ↔ Sakar`), [`datasets.py`](../src/data_preprocessing/datasets.py) aligned `16` shared descriptors into standardized units (`MDVP:Jitter(%)` paired to `locPctJitter`, percent shimmers matched, `RPDE`, `DFA`, `PPE`, `NHR`, `HNR`). Source models were evaluated bidirectionally under four scaling modes: `train_only_scaler`, `robust_train_only_scaler`, `per_cohort_transductive_scaler`, and `quantile_transductive_scaler`. Alongside fixed `0.50` decision cutoffs, we implemented strictly source-side **in-fold OOF Youden-$J$ threshold selection** maximizing balanced accuracy on source out-of-fold predictions (`0.05–0.95` grid) without touching target labels.

### 2.5 Multi-Seed Quantitative XAI Audit and Randomization Sanity Control

Quantitative XAI audits ran under strict `subject_wise` `StratifiedGroupKFold` across **`K = 5` XAI seeds (`42–46`)** for all five classifiers ([`src/xai_analysis/stability_faithfulness.py`](../src/xai_analysis/stability_faithfulness.py)). For every fold, SHAP explanations were extracted using native `LinearExplainer`, `TreeExplainer`, or training-background `PermutationExplainer` (`max_evals = max(500, 2p + 1)`), while local surrogate explanations were computed via tabular `LimeTabularExplainer` (Ribeiro et al., 2016) over the same held-out test subsets. We measured:

- **Cross-Fold Rank Stability**: Mean pairwise Spearman rank correlation ($\rho$) and Top-$k$ Jaccard overlap across the five validation folds at raw feature, hierarchical correlation-cluster, and physiological vocal-family granularities.
- **SHAP–LIME Agreement**: Mean instance-level Kendall rank correlation ($\tau$) and Top-5 feature overlap between absolute SHAP and LIME vectors.
- **Causal Faithfulness (AOPC Excess over Random Baseline)**: Sequential masking across $L = 10$ feature deletion steps using both training-mean (`0.0`) and training-median replacement (`Deletion AOPC`), additive reconstruction from masked baseline (`Insertion AOPC`), and simultaneous removal of physiological acoustic families (`Grouped Family Deletion AOPC`). Each score subtracts `3` random deletion/insertion permutations on the exact same test fold so reported metrics strictly measure attribution quality over random feature removal.
- **Adebayo Label-Randomization Sanity Check**: For seed `42`, classifiers were fit independently on training targets randomly permuted per fold, randomized-label SHAP rankings were extracted, and those placebo rankings were deleted *from the true trained model* alongside Spearman correlation between true and randomized global SHAP importances. True faithful explanations must collapse toward zero deletion AOPC excess when labels are randomized.

### 2.6 Statistical Inference

Across both `10`-seed predictive comparisons ($df = 9$) and `5`-seed XAI stability comparisons ($df = 4$), we computed exact mean differences, standard deviations of paired differences, 95% confidence intervals, and paired effect sizes (Cohen's $d_z$). Normality of paired differences was tested with Shapiro–Wilk ($\alpha = .05$): normally distributed contrasts used two-sided paired $t$-tests, whereas non-normal contrasts defaulted to two-sided Wilcoxon signed-rank tests ([`src/utils/statistics.py`](../src/utils/statistics.py)). Family-wise Type I error was controlled within each contrast family across the five models using Holm–Bonferroni step-down adjusted $p$-values ($p_{\text{Holm}}$). All numerical code is safeguarded by `11` automated tests in [`tests/`](../tests) executed under GitHub Actions CI.

---

## 3. Results

### 3.1 Collinearity Structure and Cluster Reduction

Pairwise correlation auditing confirms severe feature redundancy in both cohorts (**Figure 1**). Oxford contains `24` predictor pairs with $|\rho| \ge .90$, led by near-duplicate definitions of amplitude shimmer (`Shimmer:APQ3` vs. `Shimmer:DDA`, $\rho = .999998$, $\text{VIF} = 1.51 \times 10^7$) and frequency jitter (`MDVP:RAP` vs. `Jitter:DDP`, $\rho = .999980$, $\text{VIF} = 1.40 \times 10^6$), placing `14` of `22` predictors above $\text{VIF} > 10$ and compressing the `22` variables into **`10`** correlation clusters. High-dimensional Sakar contains `4,441` feature pairs with $|\rho| \ge .90$ (reaching $\rho = .9999999$ across consecutive log/Shannon TQWT entropy levels), which condense into **`294`** correlation clusters.

![](figures/fig2_collinearity_clusters.png)

**Figure 1.** *Absolute Spearman rank correlation matrix and hierarchical linkage dendrogram across the `22` Oxford PD voice predictors (`24` pairs $|\rho| \ge .90$; `14/22` $\text{VIF} > 10$).*

### 3.2 Leakage Inflation Across Within-Dataset Validation Regimes

Within-dataset classification metrics reveal wide discrepancies between leaky row splitting and participant-disjoint validation across both cohorts (**Figure 2**, **Table 2**, and **Table 3**). Full 10-seed distributions (means, standard deviations, PR-AUC, sensitivity, specificity, MCC, and Brier scores) appear in [`oxford_within_summary.csv`](tables/oxford_within_summary.csv) and [`sakar_within_summary.csv`](tables/sakar_within_summary.csv).

**Table 2.** *Oxford PD within-dataset performance and 10-bin calibration error (10-seed means; `195` recordings, `32` subjects).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 82.9% / .927 / .064 | 76.7% / .889 / .083 | 67.6% / .741 / .172 | 71.2% / .728 / .166 | 64.8% / .743 / .211 |
| **RandomForest** | 94.7% / .990 / .076 | 83.8% / .960 / .061 | 63.7% / .789 / .110 | 66.0% / .795 / .133 | 61.8% / .766 / .123 |
| **HistGB** | 95.2% / .989 / .027 | 86.7% / .961 / .045 | 65.1% / .757 / .157 | 68.1% / .764 / .166 | 66.2% / .761 / .158 |
| **SVM_RBF** | 91.5% / .969 / .043 | 77.9% / .874 / .053 | 64.9% / .611 / .134 | 68.1% / .593 / .165 | 60.7% / .671 / .232 |
| **MLP** | 84.0% / .915 / .112 | 66.9% / .790 / .157 | 61.3% / .718 / .152 | 63.1% / .740 / .181 | **69.1% / .794 / .195** *(Subj: 71.7% / .828)* |

**Table 3.** *Sakar PD within-dataset performance and 10-bin calibration error (10-seed means; `756` recordings, `252` subjects).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** | 92.3% / .963 / .055 | 78.0% / .875 / .113 | 71.0% / .795 / .162 | 73.7% / .831 / .103 | 71.7% / .794 / .171 |
| **RandomForest** | 94.4% / .987 / .132 | 77.8% / .940 / .095 | 70.7% / .840 / .048 | 71.3% / .855 / .071 | 72.3% / .844 / .072 |
| **HistGB** | 96.1% / .993 / .027 | 81.8% / .954 / .052 | 73.1% / .877 / .085 | 74.8% / .895 / .083 | **75.6% / .877 / .072** *(Subj: 77.2% / .896)* |
| **SVM_RBF** | 93.6% / .982 / .029 | 74.1% / .883 / .041 | 70.2% / .805 / .041 | 70.7% / .824 / .049 | 71.5% / .797 / .176 |
| **MLP** | 93.6% / .983 / .024 | 77.1% / .887 / .044 | 71.3% / .797 / .087 | 72.8% / .825 / .071 | 73.6% / .808 / .114 |

![](figures/fig1_leakage_inflation.png)

**Figure 2.** *Balanced Accuracy and ROC-AUC across five validation regimes (`10` seeds; error bars show SD) comparing pre-split SMOTE and recording-level splitting against clean subject-wise baselines on Oxford PD and Sakar PD.*

Paired inferential tests confirm that every leaky shortcut produces large, statistically uniform inflation (`10` seeds, $df = 9$). On Oxford PD, recording-level splitting (`naive_row` minus `subject_wise`) inflated Balanced Accuracy across all five architectures: `HistGB` ($+21.65\text{ pp}, 95\%\text{ CI } [19.56, 23.73], t(9) = 23.49, p_{\text{Holm}} < .001, d_z = 7.43$), `RandomForest` ($+20.09\text{ pp}, 95\%\text{ CI } [18.65, 21.53], p_{\text{Holm}} < .001, d_z = 9.99$), `SVM_RBF` ($+13.07\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.68$), `LogReg` ($+9.06\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.58$), and `MLP` ($+5.59\text{ pp}, p_{\text{Holm}} = .004, d_z = 1.44$). On larger Sakar PD, speaker leakage still inflated Balanced Accuracy by `+3.96` (`SVM_RBF`, $d_z = 4.35$) to `+8.71 pp` (`HistGB`, $95\%\text{ CI } [7.49, 9.93], d_z = 5.11$; all $p_{\text{Holm}} < .001$). Pre-split SMOTE compounded this distortion, inflating Balanced Accuracy over in-fold SMOTE by `+16.42` (`MLP`) to `+33.17 pp` (`RandomForest`, $d_z = 18.09, p_{\text{Holm}} < .001$) on Oxford and `+20.67` (`LogReg`, $d_z = 18.82$) to `+25.52 pp` (`SVM_RBF`, $d_z = 15.79$, all $p_{\text{Holm}} < .001$) on Sakar. Leakage also artificially depressed calibration error: `HistGB` appeared well-calibrated at `.027 ECE` under pre-split SMOTE (`Oxford` and `Sakar`) and `.045 ECE` under `naive_row` on Oxford, whereas true out-of-subject `HistGB ECE` climbed to **`.157`** on Oxford (`10`-seed subject-wise).

At the clinically relevant subject-aggregated level (`paired_tests_subject`), balanced sample weighting consistently helped minority-class recall on `252`-subject Sakar, raising subject Balanced Accuracy in `SVM_RBF` ($+3.75\text{ pp}, p_{\text{Holm}} < .001$), `MLP` ($+2.42\text{ pp}, p_{\text{Holm}} = .023$), and `HistGB` ($+2.37\text{ pp}, p_{\text{Holm}} = .023$, reaching **`77.2%` Balanced Accuracy** and **`.896` ROC-AUC**), while in-fold SMOTE improved subject-level `HistGB` by $+2.23\text{ pp}$ ($p_{\text{Holm}} = .010$). Conversely, on small `32`-subject Oxford (`8` controls), sample weighting improved `MLP` subject ROC-AUC ($+0.088, p_{\text{Holm}} = .004$; reaching `71.7%` Balanced Accuracy / `.828` AUC) while penalizing fixed-cutoff `LogReg` ($-5.83\text{ pp}, p_{\text{Holm}} < .001$) and `SVM_RBF` ($-9.38\text{ pp}, p_{\text{Holm}} = .008$).

### 3.3 Confounder Control: Sakar Acoustics-Only Gender Ablation

Because Sakar embeds speaker `gender` alongside acoustic signals, we re-evaluated all five models over `10` subject-wise seeds with `gender` removed (`752` features vs. `753` features; [`sakar_gender_ablation.csv`](tables/sakar_gender_ablation.csv), **Figure 5C**). Predictive generalization stayed nearly constant across every model: `HistGB` scored `74.8%` vs. `74.7%` subject Balanced Accuracy (`SubjAUC = .895` vs. `.895`; `SubjECE = .083` vs. `.082`), `LogReg` `73.7%` vs. `73.6%` (`SubjAUC = .831`), `RandomForest` `71.3%` vs. `71.4%` (`SubjAUC = .855`), `SVM_RBF` `70.7%` vs. `70.7%` (`SubjAUC = .824`), and neural `MLP` improved slightly from `72.8%` to `74.4%` subject Balanced Accuracy (`SubjAUC = .825` to `.840`). Vocal acoustics—not demographic proxy shortcuts—drive Sakar classification performance.

### 3.4 Cross-Dataset Generalization and Threshold Calibration

Bidirectional external transfer across the `16` aligned acoustic predictors exposed stark asymmetries tied to feature distribution shifts ([`cross_dataset_transfer.csv`](tables/cross_dataset_transfer.csv), **Figure 3**).

![](figures/fig5_cross_dataset_shift.png)

**Figure 3.** *(A) Subject-level external ROC-AUC across strict `train_only` standard, `RobustScaler`, and transductive `per_cohort` normalization; (B) cutoff recovery comparing fixed `0.50` thresholds against strictly train-only OOF Youden-$J$ adaptation; (C) standardized mean differences (`Sakar − Oxford`) showing extreme `PPE` drift (`SMD = +3.97`).*

Under strict `train_only_scaler` evaluation from **Oxford → Sakar**, `RandomForest` (`.721` subject AUC) and `HistGB` (`.705` subject AUC) preserved moderate disease ranking, yet every model collapsed at the default `0.50` cutoff to **`100.0%` sensitivity and `0.0%` specificity** (`SubjBalAcc = 50.0%`). Replacing `StandardScaler` with `RobustScaler` (`robust_train_only_scaler`) produced nearly identical AUC (`.722` `RandomForest`) and threshold collapse, and source-side OOF Youden-$J$ tuning offered negligible relief (`54.0%` subject Balanced Accuracy on `RandomForest`) because `PPE` shifts massively between cohorts ($\text{SMD} = +3.97$; Oxford median `0.194` vs. Sakar median `0.810`), accompanied by opposing `Shimmer` ($\text{SMD} = +1.13$) and `Jitter_pct` ($\text{SMD} = -1.01$) shifts. Only transductive target-distribution scaling partially restored class balance (`RandomForest per_cohort` OOF Youden reached `59.4%` subject Balanced Accuracy and `87.5%` specificity; `MLP quantile` reached `61.8%` Youden Balanced Accuracy and `.682` subject AUC).

Transfer in the larger-to-smaller direction (**Sakar → Oxford**) generalized cleanly. Under strict `train_only_scaler`, `LogReg` reached `.802` subject ROC-AUC (`ECE = .092`), `MLP` `.792`, `RandomForest` `.781`, and `HistGB` `.755`. Applying in-fold OOF Youden-$J$ calibration recovered substantial specificity in `LogReg`, raising subject Balanced Accuracy from **`62.5%` to `75.0%`** (`75.0%` specificity, `MCC = .447`), and elevated `MLP` from `50.0%` to `60.4%` Balanced Accuracy (`25.0%` specificity). Under `quantile_transductive_scaler`, `LogReg` attained `75.0%` subject Balanced Accuracy directly at the default `0.50` threshold (`87.5%` accuracy, `50.0%` specificity, `.833` AUC) and `MLP` reached **`.875` subject ROC-AUC** (`70.8%` Youden Balanced Accuracy).

### 3.5 Explainability Stability, Multi-Metric Faithfulness, and Randomization Sanity

Multi-seed quantitative XAI results (`K = 5` seeds `42–46`, all `5` classifiers) appear in **Table 4**, **Figure 4**, and **Figure 5**, with complete statistics archived in [`xai_audit_summary.csv`](tables/xai_audit_summary.csv) and [`xai_paired_tests.csv`](tables/xai_paired_tests.csv).

**Table 4.** *Multi-seed XAI stability (`K = 5`), multi-metric faithfulness (`Excess AOPC`), SHAP–LIME concordance, and Adebayo randomization controls.*

| Dataset | Model | Raw $\rho$ (Mean±SD) | Cluster $\rho$ | Family $\rho$ (Mean±SD, Jacc.) | Del / MedDel / Ins / GrpDel AOPC | LIME Del ($\tau$, Top-5 Ov.) | Sanity: Trained vs. RandSHAP ($\rho$) |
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

> *Note:* Holm–Bonferroni adjusted superiority over raw feature fold stability (`df = 4`): `*` $p_{\text{Holm}} < .05$, `**` $p_{\text{Holm}} < .01$, `***` $p_{\text{Holm}} \le 2.1 \times 10^{-5}$.

![](figures/fig3_xai_stability_comparison.png)

**Figure 4.** *Multi-seed (`K = 5`, mean ± SD) cross-fold SHAP rank stability across raw features, hierarchical correlation clusters, and physiological acoustic families.*

Three quantitative patterns emerge clearly. First, raw feature explanations fluctuate steeply across subject-disjoint folds whenever predictors are collinear: Oxford `LogReg` achieves only $\rho = .284 \pm .070$, and Sakar Top-5 raw feature Jaccard falls as low as `.044` (`MLP`), `.049` (`SVM_RBF`), and `.092` (`LogReg`). Summing exact Shapley values over physiological vocal families resolves that drift. On Sakar, family-level stability rises cleanly across **all five classifiers**: `LogReg` ($+.343, d_z = 16.15$), `RandomForest` ($+.330, d_z = 11.05$, Top-3 Jaccard `1.000`), `HistGB` ($+.490, d_z = 26.11$), `SVM_RBF` ($+.304, d_z = 18.43$), and `MLP` ($+.397, d_z = 12.29$, Top-3 Jaccard `1.000`; all $p_{\text{Holm}} \le 2.1 \times 10^{-5}$). All five architectures unanimously identify **`TQWT_Wavelet`**, **`MFCC_Spectral`**, and **`DWT_Wavelet`** as the top three clinical voice families on Sakar; on Oxford, **`Nonlinear_F0_Spread`** leads `LogReg`, `RandomForest`, `HistGB`, and `SVM_RBF`, alongside **`Fundamental_Freq`** and **`Shimmer_Perturbation`**.

![](figures/fig4_faithfulness_deletion_aopc.png)

**Figure 5.** *Stepwise probability drop over top-`10` attributed features masked to the training mean compared against random deletion baselines.*

![](figures/fig6_faithfulness_sanity_and_gender.png)

**Figure 6.** *(A) 5-model mean excess AOPC across standard Deletion, Insertion, and Grouped Family Deletion; (B) Adebayo label-randomization sanity control comparing trained vs. randomized-label SHAP deleted from trained models; (C) Sakar confounder ablation with and without `gender` (`753` vs. `752` features).*

Second, local surrogate LIME collapses in high-dimensional acoustic space while SHAP remains causally faithful across perturbation directions (**Figure 5**, **Figure 6A**). On 22-feature Oxford, LIME shows positive deletion faithfulness (`+.065` to `+.274`) and moderate concordance with SHAP ($\tau = .338–.424$, `57.7%–69.1%` Top-5 overlap). On `753`-feature Sakar, LIME drops to near-zero faithfulness (`Del AOPC = +.005–+.026`; `Ins AOPC = +.008–+.026`) and near-zero alignment with SHAP ($\tau = .011–.026$, `1.9%–17.0%` overlap). Conversely, SHAP achieves consistent positive excess across standard Deletion (`+.034–+.370`), Median-Mask Deletion (`+.029–+.391`), Insertion (`+.031–+.204`), and Grouped Family Deletion (`+.091–+.274`).

Third, Adebayo label-randomization sanity checks separate genuinely target-dependent attributions from structural artifacts (**Figure 6B**). On Sakar, deleting randomized-label SHAP from trained models collapses excess AOPC to zero or negative across `LogReg` (`+.424 → -.0001`), `HistGB` (`+.155 → -.0026`), `RandomForest` (`+.041 → -.0002`), and `SVM_RBF` (`+.047 → -.0155`), with `MLP` dropping from `+.073` to `+.040`. On `32`-subject Oxford, `LogReg`, `SVM_RBF`, and `HistGB` drop strongly (`SVM_RBF` `+.094 → -.012`, rank `ρ = .018`), whereas `Oxford MLP` preserves essentially identical deletion drop (`+.098` vs. `+.100`) and global rank ordering (`ρ = .957`) under label randomization.

---

## 4. Discussion

### 4.1 Reconciling High Published Accuracies With Clinical Generalization

Our `10`-seed ablation explains why literature reports above 95% disagree so sharply with clinical screening performance. Allowing even one recording from a test speaker into training (`naive_row`) lets flexible ensemble trees (`HistGB`, `RandomForest`) learn speaker identity signatures rather than PD dysphonia, adding `+20.09` to `+21.65` pp on Oxford and `+7.09` to `+8.71` pp on Sakar. Applying `SMOTE` across the unsplit table adds synthetic near-duplicates across fold boundaries, lifting AUC to `.989–.993` while masking severe miscalibration (`Oxford HistGB` `ECE` appears to be `.027` but rises nearly sixfold to `.157` under clean grouping). These estimates agree quantitatively with the reproducibility findings of Twala (2026) and Twki et al. (2026), while establishing statistical significance across `10` independent seeds under Holm–Bonferroni correction. Once speaker leakage is sealed, subject-aggregated classification reaches `68.1%–71.7%` Balanced Accuracy on Oxford and `77.2%` Balanced Accuracy (`.896` ROC-AUC) on Sakar using `HistGB`. Removing the `gender` predictor leaves Sakar performance completely intact (`74.7%` vs. `74.8%`), confirming that predictive performance reflects genuine multi-resolution acoustic signal rather than sex-ratio imbalance.

### 4.2 Why External Validation Collapses From Oxford to Sakar

External deployment across heterogeneous recording hardware and feature pipelines exposes two distinct failure modes: decision-boundary shift and feature-ranking inversion. Even though `RandomForest` and `HistGB` maintain `.705–.721` subject ROC-AUC from Oxford to Sakar, `0.0%` specificity occurs at a `0.50` cutoff because Oxford and Sakar measure `PPE` on incompatible distributional scales ($\text{SMD} = +3.97$; Sakar median `0.810` vs. Oxford `0.194`), compounded by opposing `Shimmer` and `Jitter` offsets. Because `RobustScaler` relies on source-domain quartiles and source OOF Youden-$J$ calibration cannot observe target shift, strict train-only methods cannot rescue `Oxford → Sakar` operating cutoffs without calibration data from the target site. In the reverse direction (**Sakar → Oxford**), larger training diversity yields `.755–.802` strict `train_only` AUC (`LogReg`, `MLP`, `RandomForest`, `HistGB`), and strictly source-derived OOF Youden-$J$ calibration lifts `LogReg` subject Balanced Accuracy by `+12.5` pp (`62.5% → 75.0%`), matching the best `quantile` transductive performance (`75.0%` Balanced Accuracy, `.833` AUC). External voice benchmarks must distinguish threshold miscalibration from rank-order failure and verify feature-scale harmonization explicitly before clinical thresholding.

### 4.3 Explaining Collinear Instability, High-Dimensional LIME Failure, and MLP Sanity Behavior

Empirical XAI audits explain precisely why single-split visual XAI charts fail the quantitative rigor criteria highlighted by Rettori et al. (2026). First, when predictors share $\text{VIF} > 10^6$ (`Shimmer:APQ3` vs. `Shimmer:DDA`; `MDVP:RAP` vs. `Jitter:DDP`) or $\rho > .9999$ (`TQWT` bands), individual predictors act as near-interchangeable substitutes across CV folds, reducing Top-5 feature Jaccard overlap on Sakar to `4.4%–9.2%` in `MLP`, `SVM_RBF`, and `LogReg`. Because exact Shapley values are additive, grouping at the physiological family level absorbs collinear substitution noise without introducing surrogate approximations, stabilizing cross-fold rankings across every model on Sakar (`ρ = .857–.924`) while preserving positive grouped deletion faithfulness. Second, `LIME` breaks down structurally in `753` dimensions: sampling sparse local linear surrogates around `250` perturbations in $p = 753$ yields noisy weights barely better than random feature deletion (`AOPC_excess = +.005–+.026`) and orthogonal to SHAP ($\tau \le .026$). Third, our Adebayo control caught an overlooked pathology in `Oxford MLP`: with only `~150` correlated training samples per fold and early stopping, neural SHAP rankings reflected correlated input-variance structure almost identically (`ρ = .957`, AOPC `+.098` vs. `+.100`) even when class labels were randomized. Visual neural saliency maps therefore require formal randomization controls rather than an assumption of target faithfulness.

### 4.4 Limitations

Three boundaries govern interpretation of these findings. Oxford comprises only `32` unique participants (`8` healthy controls), creating wide test-fold variance (`1–2` controls per fold) and reducing statistical power in `K = 5` paired XAI tests compared to `252`-subject Sakar. Our Deletion and Insertion AOPC protocols perturb standardized features using training-mean (`0.0`) or training-median values, evaluating marginal sensitivity rather than conditional in-manifold imputation. Finally, both public cohorts rely on pre-extracted sustained-vowel summary tables rather than continuous conversational audio waveforms or prospective longitudinal clinical follow-up.

---

## 5. Conclusion

Eliminating speaker leakage, testing confounder independence, evaluating cross-cohort calibration shifts, and quantifying XAI validity transform public PD voice benchmarks from inflated `95%+` illusions into clinically interpretable baselines. Across `10` predictive seeds, `5` XAI audit seeds, `5` architectures, and `2` canonical cohorts, participant-disjoint evaluation yields realistic baselines (`68.1%–71.7%` on Oxford; `77.2%` Balanced Accuracy / `.896` ROC-AUC on Sakar), confirms demographic gender independence on Sakar, exposes threshold collapse driven by extreme `PPE` distribution shift, demonstrates high-dimensional LIME breakdown on `753` features, validates physiological-family Shapley grouping (`ρ = .857–.924` across all models, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$), and verifies label-randomization sanity controls.

Future voice-biomarker studies should enforce four minimum reporting standards: (1) group splits strictly by participant identifier (`StratifiedGroupKFold`) with all scaling, SMOTE, and Youden-$J$ calibration isolated inside training folds; (2) report **Balanced Accuracy, Specificity, MCC, Brier Score, and ECE** aggregated per subject; (3) report **multi-seed XAI stability, Deletion/Insertion/Grouped AOPC faithfulness, and Adebayo randomization controls**; and (4) aggregate redundant acoustic attributions into **physiological families** rather than claiming isolated correlated jitter or shimmer sub-variants as standalone biomarkers.

---

## Data and Code Availability

All benchmark pipelines, SHA-256 dataset verifiers, `K = 5` multi-seed XAI evaluators, figure generators, executed walkthrough notebooks, curated tables, and `11` automated unit/leakage CI tests are openly available at [`github.com/wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics) (`v1.1.0`, MIT License). Original raw datasets remain permanently archived at the UCI Machine Learning Repository under DOIs [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) (Oxford PD) and [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) (Sakar PD).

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
