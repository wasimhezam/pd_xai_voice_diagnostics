# Leakage-Free and Collinearity-Aware Explainable Artificial Intelligence for Voice-Based Parkinson's Disease Diagnostics

**Author:** Wasim Hezam  
**Affiliation:** Department of Computer Science, Taiz University, Taiz, Yemen  
**Source Repository:** [`wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)  
**Version / Date:** Manuscript Report v1.1.0 (December 2026)

---

## Abstract

Machine learning studies on public Parkinson's disease (PD) voice datasets routinely report accuracies exceeding 95% alongside post-hoc SHAP and LIME feature-importance rankings. Empirical critiques question both halves of that pipeline: participant leakage across repeated vocalizations inflates predictive discrimination, and visual explanation charts are rarely evaluated for stability, causal faithfulness, or randomization sensitivity. We present an open, reproducible benchmark quantifying leakage distortion, probability calibration drift, inter-cohort domain shift, demographic confounding, and multi-seed Explainable Artificial Intelligence (XAI) validity across the two canonical UCI PD voice cohorts—**Oxford PD** (`195` recordings, `32` verified subject identifiers, `22` features) and **Sakar PD** (`756` recordings, `252` subjects, `753` features)—spanning `10` random seeds, `5` validation regimes, `5` classifier families (`LogReg`, `RandomForest`, `HistGB`, `SVM_RBF`, `MLP`), and `K = 5` XAI audit seeds. Subject-disjoint splitting (`StratifiedGroupKFold`) eliminates `+5.59` to `+21.65` percentage points (pp) of speaker-leakage inflation on Oxford and `+3.96` to `+8.71` pp on Sakar ($p_{\text{Holm}} \le .004$), while exposing up to `+33.17` pp of pre-split SMOTE inflation and masked calibration degradation (Oxford `HistGB` Expected Calibration Error rises from `.027` to `.157`). Removing Sakar's binary `gender` variable (`752` pure acoustic features) leaves subject-level `HistGB` discrimination unchanged (`74.8%` vs. `74.7%` Balanced Accuracy, `.895` ROC-AUC), ruling out demographic gender shortcutting. Under external transfer, extreme inter-cohort feature shift (`PPE` standardized mean difference $+3.97$) breaks fixed `0.50` cutoffs from Oxford to Sakar (`0.0%` specificity), whereas in-fold Youden-$J$ threshold recovery lifts `Sakar → Oxford` `LogReg` subject Balanced Accuracy from `62.5%` to `75.0%`. Severe collinearity (`24` Oxford pairs and `4,441` Sakar pairs with $|\rho| \ge .90$) renders raw SHAP feature rankings unstable across folds (`ρ = .284–.709` on Oxford; `.402–.619` on Sakar) and collapses LIME on `753` features (`τ = .011–.026`; deletion excess AOPC `+.005–+.026`). Exploiting Shapley additivity via physiological vocal families raises Sakar fold stability across all five architectures to `ρ = .857–.924` ($p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$), while Adebayo label-randomization controls catch feature-variance invariance in small-sample `Oxford MLP` (`ρ = .957`). We advocate strict participant-disjoint evaluation, family-level Shapley reporting, and mandatory faithfulness and randomization checks in clinical voice AI.

**Keywords:** Parkinson's disease; dysphonia; Explainable AI; SHAP; LIME; data leakage; multicollinearity; cross-dataset transfer; calibration

---

## 1. Introduction

Automated acoustic screening offers a non-invasive digital biomarker for Parkinson's disease (PD), built primarily around two benchmark tabular corpora from the UCI Machine Learning Repository: the **Oxford PD** dataset [1, 2] (`195` sustained phonations) and the **Sakar PD** classification cohort [3, 4] (`756` phonations across `753` predictors). Numerous machine learning studies on these and related speech cohorts report classification accuracies above 95% while presenting post-hoc SHapley Additive exPlanations (SHAP) [5] or Local Interpretable Model-agnostic Explanations (LIME) [6] bar charts as candidate clinical biomarkers [7–9].

Independent reproducibility audits and methodological reviews challenge both claims [9–17]. Across computational science broadly, target leakage and train-test contamination generate systematic false optimism [10], and repeated-measures biomedical studies allow flexible classifiers to memorize participant identity covariates rather than disease pathology [11]. Within PD voice screening specifically, Rettori et al. [9] reviewed `36` XAI-enabled diagnostic studies (`2021–2025`) and found that nearly half relied strictly on visual attribution plots, only six reported any quantitative XAI evaluation, and zero formally tested explanation fidelity; the same review documented published errors treating Oxford's `195` recordings as `195` independent patients. Empirical visual-only XAI studies reflect this gap: Shen et al. [7] evaluated `81` voice samples without reporting participant-grouped splitting and presented a single summary plot claiming SHAP stability, whereas Shuvo et al. [8] applied random splits to external voice/gait benchmarks alongside qualitative SHAP/LIME inspection. More recent 2025–2026 leakage audits demonstrated severe inflation from recording-level splitting on Oxford (`32` subjects) and Sakar (`252` subjects), asymmetric external transfer across shared acoustic features, clinical feature-leakage pitfalls, sex-stratified nested validation limits, and cross-linguistic fragility across Arabic and Spanish speech cohorts [12–17].

Beyond sample splitting, acoustic voice pipelines introduce severe predictor multicollinearity (`VIF > 10`) [18, 19]. Classical Multi-Dimensional Voice Program (MDVP) extracts include multiple linearly proportional transformations of period jitter and amplitude shimmer alongside nonlinear pitch spread indices [2], while high-dimensional wavelet suites stack correlated tunable $Q$-factor wavelet transform (TQWT) sub-bands and Mel-frequency cepstral coefficients (MFCCs) [4]. Standard marginal Shapley algorithms break down under correlated predictors by splitting importance weight across interchangeable features [20], yet collinear instability across validation folds goes unmeasured when papers inspect a single split [9]. Whether post-hoc explainers remain sensitive to label randomization as required by saliency sanity criteria [21], whether bidirectional causal perturbation metrics—Deletion Area Over the Perturbation Curve (AOPC) [22] and Insertion AOPC [23]—confirm explanation faithfulness across hundreds of correlated features, and whether aggregating exact Shapley attributions across physiological families [5, 24] restores cross-fold rank stability remain unquantified within one reproducible codebase.

We unify these four problems into a single automated benchmark across all five classifier families. First, we measure Balanced Accuracy, ROC-AUC, and probability calibration inflation caused by recording-level cross-validation and pre-split synthetic minority over-sampling (SMOTE) [25–27] over `10` random seeds at both recording and subject-aggregated granularities. Second, we isolate demographic `gender` confounding on Sakar (`753` vs. `752` features) [16] and evaluate four cross-cohort feature-scaling regimes paired with strictly in-fold out-of-fold (OOF) Youden-$J$ threshold adaptation [12–14, 28]. Third, we perform a `K = 5`-seed multi-metric XAI audit spanning fold rank stability, SHAP–LIME agreement, zero-baseline/median Deletion AOPC, Insertion AOPC, Grouped-Family Deletion AOPC, and Adebayo label-randomization controls [5, 6, 21–24]. Fourth, we evaluate hierarchical correlation clustering [18] and physiological family Shapley aggregation [5, 24] under Holm–Bonferroni multiple-testing control [29].

---

## 2. Materials and Methods

### 2.1 Cohorts, Checksums, and Subject-Identifier Verification

All experiments used raw CSV distributions whose cryptographic SHA-256 checksums are verified automatically before every benchmark run and pytest check ([`data/README.md`](../data/README.md), [`src/data_preprocessing/datasets.py`](../src/data_preprocessing/datasets.py)) [1, 3]. Neither corpus contains missing entries (**Table 1**).

**Table 1.** *Dataset audit and collinearity summary for the Oxford PD and Sakar PD cohorts [1–4, 12, 18, 19].*

| Cohort | Source & Reference | Recordings ($N$) | Verified Subjects (PD / HC) | PD Share | Predictors ($p$) | Pairs ($\|\rho\| \ge .90$) | Clusters |
|---|---|---:|---|---:|---:|---:|---:|
| **Oxford PD** | Little [1, 2]; UCI `10.24432/C59C74` | 195 | **32** (24 PD / 8 HC) | 75.0% | 22 | 24 (14/22 VIF $>$ 10) [19] | 10 [18] |
| **Sakar PD** | Sakar et al. [3, 4]; UCI `10.24432/C5MS4X` | 756 | **252** (188 PD / 64 HC) | 74.6% | 753 *(752 acoustic)* | 4,441 | 294 [18] |

Direct schema verification corrected a documented metadata discrepancy in Oxford PD. Although `parkinsons.names` describes `31` participants (`23` with PD and `8` healthy controls) [1, 2], parsing the `phon_R01_Sxx` subject token from `name` yields **`32` distinct subject identifiers** (`24` PD cases contributing `147` recordings; `8` healthy controls contributing `48` recordings; `6–7` phonations per speaker), matching the independent audit by Twala [12] and preventing misinterpretations noted by Rettori et al. [9]. All participant-disjoint splits partitioned strictly by those `32` verified identifiers. Sakar contains `756` recordings across `252` unique subject `id`s (`188` PD = `564` recordings; `64` controls = `192` recordings; `3` sustained vowel repetitions per participant) and `753` predictors comprising one binary `gender` variable plus `752` acoustic features covering baseline jitter/shimmer, intensity, formants, bandwidth, vocal fold stability, MFCC, discrete wavelet transform (DWT), and TQWT blocks [3, 4].

### 2.2 Multicollinearity Diagnostics and Physiological Feature Grouping

Following established collinearity diagnostic criteria [18, 19], we evaluated predictor redundancy via pairwise Spearman rank correlation ($|\rho| \ge .90$) across both datasets and Variance Inflation Factors ($\text{VIF}$) across all `22` standardized Oxford features ([`src/data_preprocessing/collinearity.py`](../src/data_preprocessing/collinearity.py)). Redundant variables were grouped through two parallel lenses: (a) empirical correlation clusters extracted via average-linkage hierarchical clustering over distance matrices $d_{ij} = 1 - |\rho_{ij}|$ cut at distance threshold `0.25` [18], and (b) domain physiological vocal families ([`src/xai_analysis/grouped_shap.py`](../src/xai_analysis/grouped_shap.py)).

On Oxford [2], predictors grouped into five physiological families: `Fundamental_Freq` (`MDVP:Fo`, `Fhi`, `Flo`), `Jitter_Perturbation` (`5` variables), `Shimmer_Perturbation` (`6` variables), `Harmonicity_Noise` (`NHR`, `HNR`), and `Nonlinear_Complexity` / `Nonlinear_F0_Spread` (`RPDE`, `DFA`, `D2`, `spread1`, `spread2`, `PPE`). On Sakar [4], predictors mapped onto their nine acoustic extraction blocks (`Demographics`, `Jitter_Perturbation`, `Shimmer_Perturbation`, `Harmonicity_Noise_VocalFold`, `Nonlinear_F0_Pulse`, `Intensity_Formant_Glottal`, `MFCC_Spectral`, `DWT_Wavelet`, `TQWT_Wavelet`). Because Shapley attributions obey exact local efficiency and additivity ($\sum_{j \in G} \phi_j = \Phi_G$) [5, 24], summing raw attributions within correlation clusters or physiological families produces exact additive group importances despite dependence distortion at the single-feature level [20].

### 2.3 Validation Regimes and Leakage Guards

We compared five 5-fold cross-validation regimes across `10` random seeds (`42–51`) implemented with `scikit-learn` [30] and `imbalanced-learn` ([`src/models/benchmark.py`](../src/models/benchmark.py)):

1. `naive_presplit_smote`: Applies `SMOTE` [25] to the entire matrix before `StratifiedKFold`, introducing both synthetic interpolation leakage and speaker leakage [10, 12, 15].
2. `naive_row`: Applies ungrouped `StratifiedKFold` directly to individual recordings, splitting speakers across training and test folds [11–14].
3. `subject_wise`: Enforces participant-disjoint `StratifiedGroupKFold` [30] with `StandardScaler` fit exclusively inside each training fold.
4. `subject_wise_smote`: Enforces `StratifiedGroupKFold` with `SMOTE` [25] restricted strictly inside each training fold pipeline [13, 16].
5. `subject_wise_weighted`: Enforces `StratifiedGroupKFold` with inverse-frequency balanced `sample_weight` during classifier fitting [12].

Automated leakage-guard tests verify zero subject overlap under `StratifiedGroupKFold` and confirm that perturbing held-out test rows leaves training scalers, SMOTE synthetic distributions, and background masking statistics invariant ([`tests/test_leakage_guards.py`](../tests/test_leakage_guards.py)) [10, 15]. For all subject-disjoint regimes, both recording-level metrics and **subject-aggregated predictions** (mean predicted probability per held-out subject prior to classification) are reported [12, 13].

### 2.4 Classifiers, Calibration Metrics, and Cross-Dataset Transfer

Each regime benchmarked five distinct classifier families: L2-regularized `LogisticRegression` (`C = 1.0`, `max_iter = 2000`) [30], `RandomForestClassifier` (`300` trees) [31], histogram-based gradient boosting (`HistGradientBoostingClassifier`, `max_features = 0.3`, `l2_regularization = 1.0`, `max_depth = 5`) [30, 32], RBF-kernel Support Vector Machine (`SVC`) calibrated via internal cross-validation (`CalibratedClassifierCV`) [30, 33], and a regularized multi-layer perceptron (`MLPClassifier`, `early_stopping = True`, L2 `1e-2`) [30]. Evaluation tracked Accuracy, Balanced Accuracy [34], Sensitivity, Specificity, ROC-AUC, PR-AUC, F1, Matthews Correlation Coefficient (`MCC`) [35], Brier Score [26], and uniform 10-bin Expected Calibration Error (`ECE`) [27].

To rule out sex-ratio shortcutting identified in recent Sakar evaluations [16], we re-ran `10` subject-wise seeds on Sakar after dropping `gender` (`752` pure acoustic predictors). For external transfer (`Oxford ↔ Sakar`) [12–14, 17], `datasets.py` aligned `16` shared acoustic predictors across standardized units (`Jitter_pct`, `Jitter_abs`, `RAP`, `PPQ`, `DDP`, `Shimmer`, `Shimmer_dB`, `APQ3`, `APQ5`, `APQ11`, `DDA`, `NHR`, `HNR`, `RPDE`, `DFA`, `PPE`; [`shared_16_features_metadata.csv`](../data/processed/shared_16_features_metadata.csv)). We compared four normalization regimes—`train_only_scaler`, `robust_train_only_scaler` (`RobustScaler`), `per_cohort_transductive_scaler`, and `quantile_transductive_scaler` [30]—alongside fixed `0.50` cutoffs versus strictly source-side **in-fold OOF Youden-$J$ threshold optimization** [28] searched across a `0.05–0.95` grid without accessing target labels.

### 2.5 Multi-Seed Quantitative XAI Audit and Randomization Sanity Control

Under strict `subject_wise` `StratifiedGroupKFold`, we executed multi-seed XAI audits across **`K = 5` seeds (`42–46`)** for all five classifiers ([`src/xai_analysis/stability_faithfulness.py`](../src/xai_analysis/stability_faithfulness.py)). Local SHAP attributions were extracted via `LinearExplainer` (`LogReg`), `TreeExplainer` (`RandomForest`, `HistGB`) [24], and training-background `PermutationExplainer` (`SVM_RBF`, `MLP`; `max_evals = max(500, 2p + 1)`) [5], paired with tabular LIME (`LimeTabularExplainer`) [6] over the same held-out test records:

1. **Cross-Fold Rank Stability**: Mean pairwise Spearman $\rho$ and Top-$k$ Jaccard similarity across validation folds at raw feature, hierarchical cluster [18], and physiological vocal-family granularities [5, 24].
2. **SHAP–LIME Agreement**: Mean instance-level Kendall $\tau$ and Top-5 feature overlap between absolute SHAP [5] and LIME [6] attributions.
3. **Causal Faithfulness (AOPC Excess over Random Baseline)**: Sequential perturbation across $L = 10$ ordered steps computing training-mean (`0.0`) Deletion AOPC [22], training-median Deletion AOPC [22], Insertion AOPC reconstructed from masked baselines [23], and Grouped Family Deletion AOPC [5, 22]. Each score subtracts `3` random orderings evaluated on the same test fold.
4. **Adebayo Label-Randomization Sanity Control** [21]: On seed `42`, classifiers were re-fit independently onto randomly permuted training labels per fold, placebo SHAP rankings were extracted, and those randomized rankings were deleted *from the original trained classifier*, paired with rank correlation between trained and placebo importances. Faithful explainers must lose causal deletion AOPC when targets are randomized [21].

### 2.6 Statistical Inference

Paired contrasts across `10` predictive seeds ($df = 9$) and `5` XAI audit seeds ($df = 4$) reported mean differences, standard deviations of paired differences, 95% confidence intervals, and paired Cohen's $d_z$ effect sizes [36] ([`src/utils/statistics.py`](../src/utils/statistics.py)). Normality of each paired difference vector was screened using the Shapiro–Wilk test ($\alpha = .05$) [37]; normal contrasts used two-sided paired $t$-tests, whereas non-normal contrasts used exact two-sided Wilcoxon signed-rank tests [38]. Multi-model family-wise Type I error was controlled within each contrast via the Holm–Bonferroni sequentially rejective procedure ($p_{\text{Holm}}$) [29]. All pipelines are verified by `11` automated unit and leakage-guard tests in [`tests/`](../tests) running in GitHub Actions CI.

---

## 3. Results

### 3.1 Collinearity Structure and Cluster Reduction

Correlation diagnostics confirm extreme acoustic predictor redundancy in both cohorts (**Figure 1**) [18, 19]. Oxford exhibits `24` predictor pairs with $|\rho| \ge .90$, led by algebraically coupled amplitude shimmer (`Shimmer:APQ3` vs. `Shimmer:DDA`, $\rho = .999998$, $\text{VIF} = 1.51 \times 10^7$) and frequency jitter (`MDVP:RAP` vs. `Jitter:DDP`, $\rho = .999980$, $\text{VIF} = 1.40 \times 10^6$) [2], placing `14` of `22` variables above $\text{VIF} > 10$ [19] and compressing the feature space into **`10`** clusters [18]. Sakar contains `4,441` feature pairs with $|\rho| \ge .90$ (reaching $\rho = .9999999$ across consecutive log and Shannon TQWT entropy levels) [4], condensing into **`294`** clusters [18].

![](figures/fig2_collinearity_clusters.png)

**Figure 1.** *Absolute Spearman rank correlation matrix and hierarchical linkage dendrogram [18] across the `22` Oxford PD voice predictors [2] (`24` pairs $|\rho| \ge .90$; `14/22` $\text{VIF} > 10$ [19]).*

### 3.2 Leakage Inflation Across Within-Dataset Validation Regimes

Within-cohort evaluation demonstrates large systematic inflation under ungrouped row splitting [11–14] and pre-split SMOTE [15, 25] across all five classifiers (**Figure 2**, **Table 2**, and **Table 3**). Full `10`-seed summary tables (including sensitivity, specificity, PR-AUC, F1, MCC [35], Brier [26], and 10-bin ECE [27]) are archived in [`oxford_within_summary.csv`](tables/oxford_within_summary.csv) and [`sakar_within_summary.csv`](tables/sakar_within_summary.csv).

**Table 2.** *Oxford PD within-dataset performance and 10-bin ECE calibration (`10`-seed means; `195` recordings, `32` subjects [1, 2, 12, 27, 34]).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** [30] | 82.9% / .927 / .064 | 76.7% / .889 / .083 | 67.6% / .741 / .172 | 71.2% / .728 / .166 | 64.8% / .743 / .211 |
| **RandomForest** [31] | 94.7% / .990 / .076 | 83.8% / .960 / .061 | 63.7% / .789 / .110 | 66.0% / .795 / .133 | 61.8% / .766 / .123 |
| **HistGB** [32] | 95.2% / .989 / .027 | 86.7% / .961 / .045 | 65.1% / .757 / .157 | 68.1% / .764 / .166 | 66.2% / .761 / .158 |
| **SVM_RBF** [30, 33] | 91.5% / .969 / .043 | 77.9% / .874 / .053 | 64.9% / .611 / .134 | 68.1% / .593 / .165 | 60.7% / .671 / .232 |
| **MLP** [30] | 84.0% / .915 / .112 | 66.9% / .790 / .157 | 61.3% / .718 / .152 | 63.1% / .740 / .181 | **69.1% / .794 / .195** *(Subj: 71.7% / .828)* |

**Table 3.** *Sakar PD within-dataset performance and 10-bin ECE calibration (`10`-seed means; `756` recordings, `252` subjects [3, 4, 27, 34]).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** [30] | 92.3% / .963 / .055 | 78.0% / .875 / .113 | 71.0% / .795 / .162 | 73.7% / .831 / .103 | 71.7% / .794 / .171 |
| **RandomForest** [31] | 94.4% / .987 / .132 | 77.8% / .940 / .095 | 70.7% / .840 / .048 | 71.3% / .855 / .071 | 72.3% / .844 / .072 |
| **HistGB** [32] | 96.1% / .993 / .027 | 81.8% / .954 / .052 | 73.1% / .877 / .085 | 74.8% / .895 / .083 | **75.6% / .877 / .072** *(Subj: 77.2% / .896)* |
| **SVM_RBF** [30, 33] | 93.6% / .982 / .029 | 74.1% / .883 / .041 | 70.2% / .805 / .041 | 70.7% / .824 / .049 | 71.5% / .797 / .176 |
| **MLP** [30] | 93.6% / .983 / .024 | 77.1% / .887 / .044 | 71.3% / .797 / .087 | 72.8% / .825 / .071 | 73.6% / .808 / .114 |

![](figures/fig1_leakage_inflation.png)

**Figure 2.** *Balanced Accuracy [34] and ROC-AUC across five validation regimes (`10` seeds; error bars denote SD) comparing pre-split SMOTE [25] and recording-level splitting [12, 13] against subject-disjoint evaluation on Oxford PD [1] and Sakar PD [3].*

Paired inferential tests confirm that every leaky regime produces statistically uniform optimism (`10` seeds, $df = 9$) [29, 36–38]. On Oxford PD [1, 2], recording-level splitting (`naive_row` minus `subject_wise`) inflated Balanced Accuracy across every architecture [11, 13]: `HistGB` ($+21.65\text{ pp}, 95\%\text{ CI } [19.56, 23.73], t(9) = 23.49, p_{\text{Holm}} < .001, d_z = 7.43$), `RandomForest` ($+20.09\text{ pp}, 95\%\text{ CI } [18.65, 21.53], p_{\text{Holm}} < .001, d_z = 9.99$), `SVM_RBF` ($+13.07\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.68$), `LogReg` ($+9.06\text{ pp}$, Wilcoxon $p_{\text{Holm}} = .004, d_z = 2.58$), and `MLP` ($+5.59\text{ pp}, p_{\text{Holm}} = .004, d_z = 1.44$). On larger Sakar PD [3, 4], speaker leakage still inflated Balanced Accuracy by `+3.96` (`SVM_RBF`, $d_z = 4.35$) to `+8.71 pp` (`HistGB`, $95\%\text{ CI } [7.49, 9.93], d_z = 5.11$; all $p_{\text{Holm}} < .001$) [12, 16]. Pre-split SMOTE [25] compounded that inflation over in-fold SMOTE by `+16.42` (`MLP`) to `+33.17 pp` (`RandomForest`, $d_z = 18.09, p_{\text{Holm}} < .001$) on Oxford and `+20.67` (`LogReg`, $d_z = 18.82$) to `+25.52 pp` (`SVM_RBF`, $d_z = 15.79$, all $p_{\text{Holm}} < .001$) on Sakar. Leakage simultaneously masked calibration error [27]: `HistGB` appeared well-calibrated at `.027 ECE` under pre-split SMOTE (`Oxford` and `Sakar`) and `.045 ECE` under `naive_row` on Oxford, whereas true out-of-subject `HistGB ECE` climbed to **`.157`** on Oxford.

At the subject-aggregated level [12, 13], balanced sample weighting improved minority-class discrimination across `252`-subject Sakar [3], raising subject Balanced Accuracy in `SVM_RBF` ($+3.75\text{ pp}, p_{\text{Holm}} < .001$), `MLP` ($+2.42\text{ pp}, p_{\text{Holm}} = .023$), and `HistGB` ($+2.37\text{ pp}, p_{\text{Holm}} = .023$, reaching **`77.2%` Balanced Accuracy** and **`.896` ROC-AUC**), while in-fold SMOTE [16, 25] improved subject-level `HistGB` by $+2.23\text{ pp}$ ($p_{\text{Holm}} = .010$). Conversely, on `32`-subject Oxford (`8` controls) [1, 12], sample weighting raised `MLP` subject ROC-AUC ($+0.088, p_{\text{Holm}} = .004$; reaching `71.7%` Balanced Accuracy / `.828` AUC) while penalizing fixed-cutoff `LogReg` ($-5.83\text{ pp}, p_{\text{Holm}} < .001$) and `SVM_RBF` ($-9.38\text{ pp}, p_{\text{Holm}} = .008$).

### 3.3 Confounder Control: Sakar Acoustics-Only Gender Ablation

Prompted by sex-specific acoustic evaluations on Sakar [16], we re-ran all five classifiers over `10` subject-wise seeds with the `gender` feature removed (`752` pure acoustic features vs. `753` features; [`sakar_gender_ablation.csv`](tables/sakar_gender_ablation.csv), **Figure 6C**). Discrimination remained unchanged across every architecture: `HistGB` achieved `74.8%` vs. `74.7%` subject Balanced Accuracy (`SubjAUC = .895` vs. `.895`; `SubjECE = .083` vs. `.082`), `LogReg` `73.7%` vs. `73.6%` (`SubjAUC = .831`), `RandomForest` `71.3%` vs. `71.4%` (`SubjAUC = .855`), `SVM_RBF` `70.7%` vs. `70.7%` (`SubjAUC = .824`), and `MLP` rose slightly from `72.8%` to `74.4%` subject Balanced Accuracy (`SubjAUC = .825` to `.840`). Acoustic speech structure—rather than demographic gender confounding [11, 16]—drives Sakar generalization.

### 3.4 Cross-Dataset Generalization and Threshold Calibration

Bidirectional transfer over the `16` shared acoustic descriptors exposed strong directional asymmetries governed by covariate shift ([`cross_dataset_transfer.csv`](tables/cross_dataset_transfer.csv), **Figure 3**) [12–14].

![](figures/fig5_cross_dataset_shift.png)

**Figure 3.** *(A) Subject-level external ROC-AUC across strict `train_only` standard, `RobustScaler` [30], and transductive `per_cohort` scaling [12]; (B) cutoff recovery comparing fixed `0.50` thresholds against strictly train-only OOF Youden-$J$ selection [28]; (C) standardized mean differences (`Sakar − Oxford`) highlighting extreme `PPE` shift (`SMD = +3.97`) [2, 4].*

Under strict `train_only_scaler` evaluation from **Oxford → Sakar**, `RandomForest` [31] (`.721` subject AUC) and `HistGB` [32] (`.705` subject AUC) preserved moderate disease ranking, yet every model collapsed at the `0.50` cutoff to **`100.0%` sensitivity and `0.0%` specificity** (`SubjBalAcc = 50.0%`), confirming directional collapse reported in prior external checks [12, 13]. Neither `RobustScaler` [30] (`.722` `RandomForest` AUC) nor source-derived OOF Youden-$J$ thresholding [28] prevented cutoff collapse (`54.0%` `RandomForest` subject Balanced Accuracy) because `PPE` shifts between cohorts by $\text{SMD} = +3.97$ (Oxford median `0.194` vs. Sakar median `0.810`) [2, 4], accompanied by `Shimmer` ($\text{SMD} = +1.13$) and `Jitter_pct` ($\text{SMD} = -1.01$) shifts. Only transductive target normalization partially restored specificity (`RandomForest per_cohort` OOF Youden reached `59.4%` subject Balanced Accuracy and `87.5%` specificity; `MLP quantile` reached `61.8%` Youden Balanced Accuracy and `.682` AUC).

Conversely, transfer from **Sakar → Oxford** generalized robustly under strict `train_only_scaler`: `LogReg` reached `.802` subject ROC-AUC (`ECE = .092`), `MLP` `.792`, `RandomForest` `.781`, and `HistGB` `.755` [12, 13]. Applying strictly source-side in-fold OOF Youden-$J$ calibration [28] recovered specificity in `LogReg`, lifting subject Balanced Accuracy from **`62.5%` to `75.0%`** (`75.0%` specificity, `MCC = .447` [35]), and raised `MLP` from `50.0%` to `60.4%` (`25.0%` specificity). Under `quantile_transductive_scaler` [30], `LogReg` reached `75.0%` default subject Balanced Accuracy (`87.5%` accuracy, `50.0%` specificity, `.833` AUC) while `MLP` achieved **`.875` subject ROC-AUC** (`70.8%` Youden Balanced Accuracy).

### 3.5 Explainability Stability, Multi-Metric Faithfulness, and Randomization Sanity

Multi-seed quantitative XAI summaries (`K = 5` seeds `42–46`, all `5` classifiers) appear in **Table 4**, **Figure 4**, and **Figure 5–Figure 6**, with complete CSV tables committed in [`xai_audit_summary.csv`](tables/xai_audit_summary.csv) and [`xai_paired_tests.csv`](tables/xai_paired_tests.csv).

**Table 4.** *Multi-seed XAI rank stability (`K = 5`), multi-metric causal faithfulness (`Excess AOPC` [22, 23]), SHAP–LIME agreement [5, 6], and Adebayo randomization controls [21].*

| Dataset | Model | Raw $\rho$ (Mean±SD) | Cluster $\rho$ [18] | Family $\rho$ (Mean±SD, Jacc.) [5, 24] | Del / MedDel / Ins / GrpDel AOPC [22, 23] | LIME Del ($\tau$, Top-5 Ov.) [6] | Sanity: Trained vs. RandSHAP ($\rho$) [21] |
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

> *Note:* Holm–Bonferroni [29] adjusted superiority over raw feature fold stability (`df = 4`): `*` $p_{\text{Holm}} < .05$, `**` $p_{\text{Holm}} < .01$, `***` $p_{\text{Holm}} \le 2.1 \times 10^{-5}$.

![](figures/fig3_xai_stability_comparison.png)

**Figure 4.** *Multi-seed (`K = 5`, mean ± SD) cross-fold SHAP rank stability [5, 24] across raw features, hierarchical correlation clusters [18], and physiological acoustic families.*

Three quantitative patterns emerge across models. First, raw feature SHAP rankings vary steeply across subject-disjoint folds under predictor dependence [18, 20]: Oxford `LogReg` averages only $\rho = .284 \pm .070$, and Sakar Top-5 raw feature Jaccard falls to `.044` (`MLP`), `.049` (`SVM_RBF`), and `.092` (`LogReg`). Summing exact Shapley values over physiological vocal families [5, 24] eliminates that instability. On Sakar, family-level stability rises cleanly across **all five architectures** [29, 36]: `LogReg` ($+.343, d_z = 16.15$), `RandomForest` ($+.330, d_z = 11.05$, Top-3 Jaccard `1.000`), `HistGB` ($+.490, d_z = 26.11$), `SVM_RBF` ($+.304, d_z = 18.43$), and `MLP` ($+.397, d_z = 12.29$, Top-3 Jaccard `1.000`; all $p_{\text{Holm}} \le 2.1 \times 10^{-5}$). All five classifiers unanimously rank **`TQWT_Wavelet`**, **`MFCC_Spectral`**, and **`DWT_Wavelet`** [4] as the top three clinical blocks on Sakar; on Oxford, **`Nonlinear_F0_Spread`** leads `LogReg`, `RandomForest`, `HistGB`, and `SVM_RBF`, alongside **`Fundamental_Freq`** and **`Shimmer_Perturbation`** [2].

![](figures/fig4_faithfulness_deletion_aopc.png)

**Figure 5.** *Stepwise probability drop over top-`10` attributed features masked to the training mean compared against random deletion baselines [22, 23].*

![](figures/fig6_faithfulness_sanity_and_gender.png)

**Figure 6.** *(A) 5-model mean excess AOPC across standard Deletion [22], Insertion [23], and Grouped Family Deletion; (B) Adebayo label-randomization sanity control [21] comparing trained vs. randomized-label SHAP deleted from trained models; (C) Sakar gender confounder ablation (`753` vs. `752` features) [16].*

Second, local surrogate LIME [6] fails in high-dimensional acoustic spaces whereas SHAP [5, 24] retains causal faithfulness across both deletion and insertion directions (**Figure 5**, **Figure 6A**). On `22`-feature Oxford, LIME shows positive deletion faithfulness (`+.065` to `+.274`) and moderate agreement with SHAP ($\tau = .338–.424$, `57.7%–69.1%` Top-5 overlap). On `753`-feature Sakar, LIME drops to near-random deletion faithfulness (`Del AOPC = +.005–+.026`; `Ins AOPC = +.008–+.026`) and near-zero concordance with SHAP ($\tau = .011–.026$, `1.9%–17.0%` overlap), directly challenging unvalidated LIME plots [8, 9, 14]. SHAP maintains positive excess across standard Deletion (`+.034–+.370`) [22], Median-Mask Deletion (`+.029–+.391`), Insertion (`+.031–+.204`) [23], and Grouped Family Deletion (`+.091–+.274`).

Third, Adebayo label-randomization sanity checks [21] separate target-dependent attributions from structural artifacts (**Figure 6B**). On Sakar, deleting randomized-label SHAP from trained models collapses excess AOPC to zero or negative across `LogReg` (`+.424 → -.0001`), `HistGB` (`+.155 → -.0026`), `RandomForest` (`+.041 → -.0002`), and `SVM_RBF` (`+.047 → -.0155`), with `MLP` dropping from `+.073` to `+.040`. On `32`-subject Oxford, `LogReg`, `SVM_RBF`, and `HistGB` drop strongly (`SVM_RBF` `+.094 → -.012`, rank `ρ = .018`), whereas `Oxford MLP` retains essentially identical deletion AOPC (`+.098` vs. `+.100`) and global rank ordering (`ρ = .957`) under label randomization [21].

---

## 4. Discussion

### 4.1 Reconciling High Published Accuracies With Clinical Generalization

Our `10`-seed ablation explains why published PD voice accuracies above `95%` [7–9] diverge sharply from clinical screening performance [12–14, 16]. Allowing even one recording from a test speaker into training (`naive_row`) lets ensemble trees [31, 32] memorize speaker identity covariates rather than disease dysphonia [11–13], inflating Balanced Accuracy by `+20.09` to `+21.65` pp on Oxford and `+7.09` to `+8.71` pp on Sakar. Applying `SMOTE` [25] before cross-validation compounds identity leakage with cross-fold synthetic neighbor interpolation, pushing ROC-AUC to `.989–.993` while disguising calibration error (`Oxford HistGB` `ECE` appears to be `.027` but climbs nearly sixfold to `.157` under clean participant splits) [15, 27]. Once participant grouping is enforced, subject-aggregated classification yields realistic baselines (`68.1%–71.7%` Balanced Accuracy on Oxford; `77.2%` Balanced Accuracy / `.896` ROC-AUC on Sakar with `HistGB`), aligning with recent reproducibility benchmarks [12, 13, 16]. Removing `gender` leaves Sakar accuracy unchanged (`74.7%` vs. `74.8%`), ruling out demographic sex shortcutting [11, 16].

### 4.2 Why External Validation Collapses From Oxford to Sakar

External deployment across independent recording setups exposes two distinct failures: feature-scale shift and operating threshold miscalibration [12–14, 17]. Even where `RandomForest` [31] and `HistGB` [32] preserve `.705–.721` subject ROC-AUC from Oxford to Sakar, fixed `0.50` cutoffs collapse to `0.0%` specificity because Oxford and Sakar compute `PPE` across disjoint scales ($\text{SMD} = +3.97$; Sakar median `0.810` vs. Oxford `0.194`) alongside opposing `Shimmer` and `Jitter` offsets [2, 4]. Neither `RobustScaler` [30] (which depends on source quartiles) nor source-derived Youden-$J$ cutoffs [28] can compensate for unseen cohort shift from Oxford to Sakar [12, 13]. In the reverse direction (**Sakar → Oxford**), larger training sample diversity yields `.755–.802` strict train-only AUC across four architectures, and source-side OOF Youden-$J$ calibration [28] lifts `LogReg` subject Balanced Accuracy by `+12.5` pp (`62.5% → 75.0%`), matching `quantile` target alignment (`75.0%` Balanced Accuracy, `.833` AUC). External voice studies should therefore separate rank-order transfer from cutoff calibration and explicitly audit feature scale harmony before thresholding [12, 14, 17].

### 4.3 Explaining Collinear Instability, High-Dimensional LIME Failure, and MLP Sanity Behavior

Empirical XAI audits explain why single-split visual XAI charts fail the quantitative validity criteria raised by Rettori et al. [9]. When predictors exhibit $\text{VIF} > 10^6$ [19] (`Shimmer:APQ3` vs. `Shimmer:DDA`; `MDVP:RAP` vs. `Jitter:DDP`) [2] or $\rho > .9999$ (`TQWT` sub-bands) [4], marginal explainers split attribution weights arbitrarily across collinear substitutes across validation folds [18, 20], cutting Top-5 Sakar feature Jaccard overlap to `4.4%–9.2%` in `MLP`, `SVM_RBF`, and `LogReg`. Exploiting Shapley additivity [5, 24] over physiological acoustic families absorbs collinear substitution drift without surrogate approximations [20], raising Sakar stability across every model (`ρ = .857–.924`) while preserving positive grouped causal faithfulness [22]. In contrast, `LIME` [6] fails structurally in `753` dimensions: local sparse linear surrogates trained on `250` perturbations in $p = 753$ yield near-random deletion curves (`AOPC_excess = +.005–+.026`) [22, 23] and rank noise relative to SHAP ($\tau \le .026$). Lastly, the Adebayo label-randomization control [21] caught feature-variance invariance in `Oxford MLP`: trained on only `~150` correlated samples per fold with early stopping [30], neural SHAP rankings reflected correlated input dispersion (`ρ = .957`, AOPC `+.098` vs. `+.100`) even on shuffled labels. Visual neural explanations therefore require formal randomization controls rather than unverified trust [9, 21].

### 4.4 Limitations

Three constraints bound these conclusions. Oxford includes only `32` unique participants (`8` healthy controls) [1, 12], amplifying fold-to-fold test variance (`1–2` controls per fold) and reducing paired power across `K = 5` XAI audits relative to `252`-subject Sakar [3]. Both Deletion [22] and Insertion [23] AOPC protocols mask standardized features using marginal training-mean (`0.0`) or training-median values rather than conditional in-manifold imputation [20]. Both public corpora also consist of pre-computed sustained-vowel feature vectors rather than raw continuous speech waveforms or multi-site longitudinal follow-ups [15, 17].

---

## 5. Conclusion

Eliminating speaker leakage, controlling demographic confounding, testing cross-cohort calibration shifts, and quantifying XAI validity convert inflated `95%+` PD voice benchmarks into realistic clinical baselines [9, 12, 13]. Across `10` predictive seeds, `5` XAI audit seeds, `5` classifier families, and `2` canonical UCI cohorts, participant-disjoint validation achieves `68.1%–71.7%` Balanced Accuracy on Oxford and `77.2%` Balanced Accuracy (`.896` ROC-AUC) on Sakar, confirms `gender`-independent acoustic discrimination on Sakar [16], diagnoses threshold failure caused by `PPE` scale shift [2, 4], demonstrates LIME failure on `753` predictors [6, 22, 23], proves physiological-family Shapley grouping efficacy (`ρ = .857–.924` across all models, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$) [5, 24, 29], and surfaces label-randomization invariance in small-sample neural models [21].

Future clinical voice AI studies should adopt four minimum methodological standards: (1) group splits strictly by participant identifier (`StratifiedGroupKFold`) [12, 13, 30] with scaling, SMOTE [25], and Youden-$J$ calibration [28] isolated inside training folds; (2) report **Balanced Accuracy, Specificity, MCC, Brier Score, and ECE** aggregated per participant [26, 27, 34, 35]; (3) quantify **multi-seed fold stability, Deletion/Insertion/Grouped AOPC faithfulness, and Adebayo randomization checks** [9, 21–23]; and (4) report **physiological-family Shapley attributions** [5, 20, 24] rather than interpreting collinear jitter or shimmer clones as independent biomarkers [2, 18, 19].

---

## Data and Code Availability

All benchmark pipelines, SHA-256 dataset verifiers, `K = 5` multi-seed XAI evaluators, figure generators, executed walkthrough notebooks, curated tables, and `11` automated pytest leakage/XAI CI tests are openly available at [`github.com/wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics) (`v1.1.0`, MIT License). Original raw datasets remain permanently archived at the UCI Machine Learning Repository under DOIs [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) [1] and [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) [3].

---

## References

[1] Little, M. A. (2007). *Parkinsons* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74

[2] Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. https://doi.org/10.1109/TBME.2008.2005954

[3] Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2018). *Parkinson's Disease Classification* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MS4X

[4] Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. *Applied Soft Computing*, 74, 255–263. https://doi.org/10.1016/j.asoc.2018.10.022

[5] Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. https://doi.org/10.48550/arXiv.1705.07874

[6] Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778

[7] Shen, M., Mortezaagha, P., & Rahgozar, A. (2025). Explainable artificial intelligence to diagnose early Parkinson's disease via voice analysis. *Scientific Reports*, 15, 11687. https://doi.org/10.1038/s41598-025-96575-6

[8] Shuvo, H. I., Rabbi, G., Assaduzzaman, M., Mahamud, E., Fahad, N., & Liew, T. H. (2026). Advancing early Parkinson's detection: A hybrid ensemble model with SHAP and LIME interpretability. *Informatics in Medicine Unlocked*, 65, 101801. https://doi.org/10.1016/j.imu.2026.101801

[9] Rettori, L., Rovini, E., Fujita, H., & Cavallo, F. (2026). Explainable Artificial Intelligence for Clinical Trust in Parkinson's Disease: A Scoping Review on Non-Invasive Digital Biomarkers. *WIREs Data Mining and Knowledge Discovery*, 16, e70131. https://doi.org/10.1002/widm.70131

[10] Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

[11] Chaibub Neto, E., Pratap, A., Perumal, T. M., Tummalacherla, M., Snyder, P., Bot, B. M., Trister, A. D., Friend, S. H., Mangravite, L. M., & Omberg, L. (2019). Detecting the impact of subject characteristics on machine learning-based diagnostic applications. *npj Digital Medicine*, 2, 99. https://doi.org/10.1038/s41746-019-0178-x

[12] Twala, B. (2026). Evaluation design, class imbalance, and cross-dataset generalisation in voice-based Parkinson's disease detection: A reproducibility report. *Intelligence-Based Medicine*, 16, 100499. https://doi.org/10.1016/j.ibmed.2026.100499

[13] Twki, S. M., Fahim, M. R. I., & Masum, H. M. (2026). A Leakage-Aware Comparative Evaluation of Machine Learning Models for Voice-Based Parkinson's Disease Screening, With External Validation on an Independent Cohort. *Engineering Reports*, 8, e71113. https://doi.org/10.1002/eng2.71113

[14] Ahammad, I. (2026). Generalization over accuracy: A cross-dataset, explainable, and federated learning framework for Parkinson's disease detection. *DIGITAL HEALTH*, 12, 20552076261467837. https://doi.org/10.1177/20552076261467837

[15] Starcke, J., Spadafora, J., Spadafora, J., Spadafora, P., & Toma, M. (2025). The Effect of Data Leakage and Feature Selection on Machine Learning Performance for Early Parkinson's Disease Detection. *Bioengineering*, 12(8), 845. https://doi.org/10.3390/bioengineering12080845

[16] Briscoe, D. K., Castedo, R. V., Clarke, P., Stella, D. D., & Deng, J. D. (2026). Interpretable voice-based Parkinson's detection: sex-specific acoustic biomarkers with subject-level nested cross-validation. *Biomedical Signal Processing and Control*, 126, 111014. https://doi.org/10.1016/j.bspc.2026.111014

[17] Hassanat, A. B. A., Tarawneh, A. S., Al-khlifeh, E., Almahadin, A. O., Alghamdi, M., Almohammadi, K., Alrashidi, M., Alhasanat, L. A., & Al-Nawafleh, A. H. (2026). Machine Learning-Based Detection of Parkinson's Disease From Arabic Speech: A Cross-Linguistic Validation Study. *Journal of Central Nervous System Disease*, 18, 11795735261448278. https://doi.org/10.1177/11795735261448278

[18] Dormann, C. F., Elith, J., Bacher, S., Buchmann, C. M., Carl, G., Carré, G., García Marquéz, J. R., Gruber, B., Lafourcade, B., Leitão, P. J., Münkemüller, T., McClean, C. J., Osborne, P. E., Reineking, B., Schröder, B., Skidmore, A. K., Zurell, D., & Lautenbach, S. (2013). Collinearity: a review of methods to deal with it and a simulation study evaluating their performance. *Ecography*, 36(1), 27–46. https://doi.org/10.1111/j.1600-0587.2012.07348.x

[19] O'Brien, R. M. (2007). A Caution Regarding Rules of Thumb for Variance Inflation Factors. *Quality & Quantity*, 41(5), 673–690. https://doi.org/10.1007/s11135-006-9018-6

[20] Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. *Artificial Intelligence*, 298, 103502. https://doi.org/10.1016/j.artint.2021.103502

[21] Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. *Advances in Neural Information Processing Systems (NeurIPS)*. https://doi.org/10.48550/arXiv.1810.03292

[22] Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. *IEEE Transactions on Neural Networks and Learning Systems*, 28(11), 2660–2673. https://doi.org/10.1109/TNNLS.2016.2599820

[23] Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. *British Machine Vision Conference (BMVC)*. https://doi.org/10.48550/arXiv.1806.07421

[24] Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9

[25] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953

[26] Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2

[27] Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 29(1), 2901–2907. https://doi.org/10.1609/aaai.v29i1.9602

[28] Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, 3(1), 32–35. https://doi.org/10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3

[29] Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

[30] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

[31] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324

[32] Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

[33] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632. https://doi.org/10.1145/1102351.1102430

[34] Brodersen, K. H., Ong, C. S., Stephan, K. E., & Buhmann, J. M. (2010). The Balanced Accuracy and Its Posterior Distribution. *International Conference on Pattern Recognition (ICPR)*, 3121–3124. https://doi.org/10.1109/ICPR.2010.764

[35] Chicco, D., & Jurman, G. (2020). The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. *BMC Genomics*, 21, 6. https://doi.org/10.1186/s12864-019-6413-7

[36] Lakens, D. (2013). Calculating and reporting effect sizes to facilitate cumulative science: a practical primer for t-tests and ANOVAs. *Frontiers in Psychology*, 4, 863. https://doi.org/10.3389/fpsyg.2013.00863

[37] Shapiro, S. S., & Wilk, M. B. (1965). An Analysis of Variance Test for Normality (Complete Samples). *Biometrika*, 52(3–4), 591–611. https://doi.org/10.1093/biomet/52.3-4.591

[38] Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968
