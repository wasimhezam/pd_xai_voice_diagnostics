# Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics

**Author:** Wasim Hezam  
**Affiliation:** Department of Computer Science, Taiz University, Taiz, Yemen  
**Source Repository:** [`wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)  
**Version / Date:** Manuscript Report v1.1.0 (December 2026)

---

## Abstract

Post-hoc explainability methods—chiefly SHAP and LIME—are widely used to interpret machine learning models on public Parkinson's disease (PD) voice datasets, yet scoping reviews show that clinical studies rely almost exclusively on single-split visual plots without quantifying explanation stability, causal faithfulness, or randomization sensitivity. Because recent reproducibility audits have already documented participant-leakage inflation and cross-cohort accuracy drops on the two canonical UCI voice benchmarks, we enforce participant-disjoint evaluation (`StratifiedGroupKFold`), demographic `gender` removal, and external threshold calibration strictly as a **clean validation baseline**, shifting empirical focus directly to **why post-hoc explanations break under acoustic multicollinearity and high dimensionality**. Across **Oxford PD** (`195` recordings, `32` verified subjects, `22` predictors) and **Sakar PD** (`756` recordings, `252` subjects, `753` predictors), extreme predictor redundancy (`24` Oxford pairs with $|\rho| \ge .90$, VIF up to $1.51 \times 10^7$; `4,441` Sakar pairs) drives severe fold-to-fold SHAP rank instability (`ρ = .284–.709` on Oxford; `.402–.619` on Sakar; Top-5 Sakar Jaccard as low as `.044`). Increasing dimensionality from `22` to `753` features causes local surrogate LIME to fail causally ($\tau = .011–.026$ against SHAP; deletion excess AOPC `+.005–+.026`), whereas SHAP retains consistent positive excess across Deletion, Median-Mask Deletion, Insertion, and Grouped Deletion AOPC (`K = 5` audit seeds across `LogReg`, `RandomForest`, `HistGB`, `SVM_RBF`, and `MLP`). Exploiting Shapley additivity via physiological vocal families (`TQWT_Wavelet`, `MFCC_Spectral`, `DWT_Wavelet`) raises Sakar cross-fold rank stability across all five classifier architectures to **`ρ = .857–.924`** ($p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$). Finally, Adebayo label-randomization sanity controls collapse attributions on all core Sakar models (`<= 0` excess AOPC) yet expose target-insensitive variance capture in small-sample `Oxford MLP` (`ρ = .957`, deletion excess `+.098` trained vs. `+.100` randomized-label). Valid clinical voice XAI requires participant-disjoint baselines paired with multi-seed stability auditing, bidirectional perturbation faithfulness, physiological-family Shapley grouping, and mandatory randomization controls.

**Keywords:** Explainable AI; Parkinson's disease; SHAP; LIME; multicollinearity; causal faithfulness; AOPC; sanity checks; data leakage

---

## 1. Introduction

Machine learning screening from sustained vowel recordings offers a widely studied digital biomarker for Parkinson's disease (PD), anchored primarily around two tabular UCI repositories: **Oxford PD** [1, 2] (`195` phonations) and **Sakar PD** [3, 4] (`756` phonations, `753` predictors). Across this literature, classifiers routinely report accuracies above 95% alongside post-hoc SHapley Additive exPlanations (SHAP) [5] or Local Interpretable Model-agnostic Explanations (LIME) [6] plots nominating individual acoustic biomarkers [7–9].

Growing reproducibility evidence demonstrates that predictive validation in these cohorts cannot be taken at face value [9–17]. Across data-intensive science, leakage across train-test splits distorts accuracy [10], and repeated vocalizations per participant allow tree and kernel classifiers to memorize speaker identity traits [11]. On PD voice benchmarks specifically, recent 2025–2026 audits have already quantified speaker-leakage inflation under grouped nested cross-validation, cross-cohort generalization limits across Oxford (`32` subjects) and Sakar (`252` subjects), sex-specific modeling via in-fold resampling, clinical target-feature leakage, and cross-linguistic fragility across Arabic and Spanish recordings [12–17].

By contrast, the **explainability crisis** identified alongside predictive leakage remains largely unmeasured in executable benchmarks. In a scoping review of `36` XAI studies on non-invasive PD biomarkers (`2021–2025`), Rettori et al. [9] documented that nearly half offered strictly descriptive visual plots, only six applied quantitative XAI evaluations, and **zero** formally tested explanation fidelity; published studies also routinely inspect a single global plot while asserting stability without measurement [7, 8] or confusing Oxford's `195` recordings with `195` subjects [9]. Acoustic feature suites compound this problem mathematically: MDVP perturbation sets contain algebraically proportional variants of period jitter and amplitude shimmer (`VIF > 10`) [2, 18, 19], whereas Sakar extracts stack hundreds of correlated tunable $Q$-factor wavelet transform (TQWT) and Mel-frequency cepstral coefficients (MFCCs) [4]. Under strong feature dependence, marginal Shapley attributions split importance unpredictably across interchangeable predictors across validation folds [20], local linear surrogates suffer in high dimensionality [6], and neural saliency rankings can reflect input geometry rather than target labels [21]. Without bidirectional perturbation checks—Deletion Area Over the Perturbation Curve (AOPC) [22] and Insertion AOPC [23]—alongside randomization controls [21] and additive grouping [5, 24], clinical trust in single-split voice biomarker plots rests on unverified visual inspection [9].

To isolate **how and why post-hoc XAI explanations fail under acoustic multicollinearity and high dimensionality**, we treat leakage-free validation explicitly as a clean modeling prerequisite rather than our primary discovery. Over `10` predictive seeds across `5` validation regimes (including pre-split SMOTE [25], calibration error [26, 27], Sakar `gender` exclusion [16], and Youden-$J$ cross-cohort adaptation [28, 29]), we first establish participant-disjoint models free of speaker and demographic shortcuts. Over `K = 5` XAI audit seeds across all five model architectures, we then test four core XAI questions: (1) how steeply collinearity destabilizes raw SHAP rankings across folds; (2) whether LIME breaks down causally on `753` features relative to `22` features; (3) whether additive physiological-family Shapley grouping [5, 24] yields statistically significant rank stability gains under Holm–Bonferroni correction [29]; and (4) whether Adebayo label-randomization sanity controls [21] confirm target sensitivity across linear, tree, kernel, and neural models.

---

## 2. Materials and Methods

### 2.1 Cohorts, Checksums, and Subject-Identifier Verification

All experiments ran directly on verified raw CSV files whose SHA-256 digests are checked automatically before every benchmark and test run ([`data/README.md`](../data/README.md), [`src/data_preprocessing/datasets.py`](../src/data_preprocessing/datasets.py)) [1, 3]. Neither dataset contains missing values (**Table 1**).

**Table 1.** *Dataset audit and collinearity summary for the Oxford PD and Sakar PD cohorts [1–4, 12, 18, 19].*

| Cohort | Source & Reference | Recordings ($N$) | Verified Subjects (PD / HC) | PD Share | Predictors ($p$) | Pairs ($\|\rho\| \ge .90$) | Clusters |
|---|---------------------|---:|---|---:|---:|---:|---:|
| **Oxford PD** | Little [1, 2]; `10.24432/C59C74` | 195 | **32** (24 PD / 8 HC) | 75.0% | 22 | 24 (14/22 VIF $>$ 10) [19] | 10 [18] |
| **Sakar PD** | Sakar et al. [3, 4]; `10.24432/C5MS4X` | 756 | **252** (188 PD / 64 HC) | 74.6% | 753 *(752 acoustic)* | 4,441 | 294 [18] |

Consistent with independent verification by Twala [12], parsing the `phon_R01_Sxx` participant identifier in `parkinsons.data` resolves an error in `parkinsons.names`: although `parkinsons.names` describes `31` individuals (`23` PD) [1, 2], the file contains **`32` distinct subject IDs** (`24` PD = `147` recordings; `8` healthy controls = `48` recordings; `6–7` phonations per speaker) [12], avoiding speaker-count ambiguity highlighted in [9]. Sakar comprises `756` recordings from `252` unique subject `id`s (`188` PD = `564` recordings; `64` controls = `192` recordings; `3` repetitions per subject) across `753` predictors combining binary `gender` with `752` acoustic baseline, intensity, formant, bandwidth, vocal-fold, MFCC, discrete wavelet transform (DWT), and TQWT variables [3, 4].

### 2.2 Multicollinearity Diagnostics and Physiological Feature Grouping

Guided by established collinearity protocols [18, 19], predictor redundancy was quantified on standardized predictors via pairwise Spearman rank correlation ($|\rho| \ge .90$) and Oxford Variance Inflation Factors ($\text{VIF}$) ([`src/data_preprocessing/collinearity.py`](../src/data_preprocessing/collinearity.py)). Redundant variables were aggregated in two ways ([`src/xai_analysis/grouped_shap.py`](../src/xai_analysis/grouped_shap.py)): (a) average-linkage hierarchical clustering over $d_{ij} = 1 - |\rho_{ij}|$ thresholded at `0.25` [18], and (b) established physiological acoustic families.

On Oxford [2], variables partition into five vocal domains: `Fundamental_Freq` (`MDVP:Fo`, `Fhi`, `Flo`), `Jitter_Perturbation` (`5` variables), `Shimmer_Perturbation` (`6` variables), `Harmonicity_Noise` (`NHR`, `HNR`), and `Nonlinear_Complexity` / `Nonlinear_F0_Spread` (`RPDE`, `DFA`, `D2`, `spread1`, `spread2`, `PPE`). On Sakar [4], variables map directly onto nine acoustic families (`Demographics`, `Jitter_Perturbation`, `Shimmer_Perturbation`, `Harmonicity_Noise_VocalFold`, `Nonlinear_F0_Pulse`, `Intensity_Formant_Glottal`, `MFCC_Spectral`, `DWT_Wavelet`, `TQWT_Wavelet`). Because exact Shapley values obey local efficiency and additivity [5, 24], summing feature attributions across all predictors belonging to cluster or family $G$ directly yields exact group-level Shapley attributions without modifying classifier decisions despite single-feature correlation splitting [20].

### 2.3 Prerequisite Clean Validation Regimes and Leakage Guards

To establish an uncontaminated modeling baseline prior to XAI auditing, five 5-fold CV regimes were executed over `10` random seeds (`42–51`) in `scikit-learn` [30] and `imbalanced-learn` ([`src/models/benchmark.py`](../src/models/benchmark.py)):

1. `naive_presplit_smote`: Runs `SMOTE` [25] globally prior to `StratifiedKFold`, creating synthetic neighbor and identity leakage [10, 12, 15].
2. `naive_row`: Runs ungrouped `StratifiedKFold` directly across repeated recordings [11–14].
3. `subject_wise`: Clean participant-disjoint `StratifiedGroupKFold` [30] with `StandardScaler` fit strictly inside each training fold.
4. `subject_wise_smote`: `StratifiedGroupKFold` confining `SMOTE` [25] strictly to training folds via `imblearn.pipeline.Pipeline` [13, 16].
5. `subject_wise_weighted`: `StratifiedGroupKFold` weighting training samples inversely by class frequency [12].

Automated leakage-guard tests enforce zero participant overlap under `StratifiedGroupKFold` and invariance of scalers, SMOTE interpolation, and masking baselines to held-out test records ([`tests/test_leakage_guards.py`](../tests/test_leakage_guards.py)) [10, 15]. Both recording-level and **subject-aggregated probability metrics** are reported [12, 13].

### 2.4 Classifiers, Calibration, Gender Control, and Cross-Cohort Transfer

Five classifier architectures spanning linear, bagging, gradient-boosted, kernel, and neural models were evaluated: L2-regularized `LogisticRegression` (`C = 1.0`, `max_iter = 2000`) [30], `RandomForestClassifier` (`300` trees) [31], `HistGradientBoostingClassifier` (`max_features = 0.3`, `l2_regularization = 1.0`, `max_depth = 5`) [30, 32], RBF-kernel `SVC` calibrated via internal CV (`CalibratedClassifierCV`) [30, 33], and `MLPClassifier` (`early_stopping = True`, L2 `1e-2`) [30]. Evaluation tracked Accuracy, Balanced Accuracy [34], Sensitivity, Specificity, ROC-AUC, PR-AUC, F1, Matthews Correlation Coefficient (`MCC`) [35], Brier Score [26], and uniform 10-bin Expected Calibration Error (`ECE`) [27].

To confirm that Sakar's discrimination stems from acoustic structure rather than sex-ratio imbalance [16], all models were re-evaluated over `10` subject-wise seeds with `gender` removed (`752` pure acoustic descriptors). External transfer (`Oxford ↔ Sakar`) [12–14, 17] harmonized `16` shared predictors ([`shared_16_features_metadata.csv`](../data/processed/shared_16_features_metadata.csv)) across `train_only_scaler`, `robust_train_only_scaler` (`RobustScaler`), `per_cohort_transductive_scaler`, and `quantile_transductive_scaler` [30], comparing fixed `0.50` thresholds against strictly train-only in-fold OOF Youden-$J$ cutoffs [28] (`0.05–0.95` grid). To quantify finite-cohort uncertainty on the external test subjects (`32` Oxford; `252` Sakar), every deployed model and fixed cutoff was evaluated over `2,000` class-stratified subject-level bootstrap resamples ([`subject_stratified_bootstrap_ci`](../src/utils/statistics.py)), preserving exact PD/HC cohort counts on every replicate to yield percentile `95%` confidence intervals (`CI`).

### 2.5 Multi-Seed Quantitative XAI Audit and Randomization Sanity Control

All XAI audits operated exclusively on clean `subject_wise` `StratifiedGroupKFold` models across **`K = 5` audit seeds (`42–46`)** ([`src/xai_analysis/stability_faithfulness.py`](../src/xai_analysis/stability_faithfulness.py)). SHAP vectors were computed via `LinearExplainer` (`LogReg`), `TreeExplainer` (`RandomForest`, `HistGB`) [24], and training-background `PermutationExplainer` (`SVM_RBF`, `MLP`; `max_evals = max(500, 2p + 1)`) [5], paired with tabular LIME (`LimeTabularExplainer`) [6] on matching test subsets:

1. **Cross-Fold Rank Stability**: Mean pairwise Spearman $\rho$ and Top-$k$ Jaccard overlap across the five folds at raw feature, correlation-cluster [18], and physiological-family [5, 24] granularities.
2. **SHAP–LIME Agreement**: Mean instance-level Kendall $\tau$ and Top-5 overlap between absolute SHAP [5] and LIME [6] importances.
3. **Multi-Metric Causal Faithfulness (AOPC Excess)**: Sequential top-$k$ masking across $L = 10$ steps computing training-mean (`0.0`) Deletion AOPC [22], training-median Deletion AOPC [22], Insertion AOPC reconstructed from masked baselines [23], and Grouped Family Deletion AOPC [5, 22], subtracting `3` matched random feature permutations per fold.
4. **Adebayo Label-Randomization Sanity Control** [21]: For seed `42`, classifiers were fit independently on training targets randomly permuted per fold, placebo SHAP rankings were extracted, and those randomized rankings were deleted *from the trained model*, alongside rank correlation between trained and randomized global SHAP importances [21].

### 2.6 Statistical Inference

Paired contrasts over `10` predictive seeds ($df = 9$) and `5` XAI audit seeds ($df = 4$) reported mean differences, difference SDs, 95% CIs, and paired Cohen's $d_z$ effect sizes [36] ([`src/utils/statistics.py`](../src/utils/statistics.py)). Paired difference normality was tested via Shapiro–Wilk (*α* = .05) [37]; normal contrasts used two-sided paired $t$-tests and non-normal contrasts used exact Wilcoxon signed-rank tests [38], adjusted across the five architectures using Holm–Bonferroni correction ($p_{\text{Holm}}$) [29]. All workflows are guarded by `14` automated unit/leakage tests in [`tests/`](../tests) executed on GitHub Actions CI.

---

## 3. Results

### 3.1 Acoustic Multicollinearity and Prerequisite Leakage-Free Baselines

Correlation profiling confirms heavy predictor coupling across both voice cohorts (**Figure 1**) [18, 19]. Oxford exhibits `24` feature pairs with $|\rho| \ge .90$—peaking at near-identical shimmer (`Shimmer:APQ3` vs. `Shimmer:DDA`, $\rho = .999998$, $\text{VIF} = 1.51 \times 10^7$) and jitter transforms (`MDVP:RAP` vs. `Jitter:DDP`, $\rho = .999980$, $\text{VIF} = 1.40 \times 10^6$) [2]—placing `14/22` descriptors above $\text{VIF} > 10$ [19] and collapsing to **`10`** clusters [18]. High-dimensional Sakar exhibits `4,441` collinear pairs with $|\rho| \ge .90$ (reaching $\rho = .9999999$ across adjacent TQWT entropy coefficients) [4], grouping into **`294`** correlation clusters [18].

![](figures/fig2_collinearity_clusters.png)

**Figure 1.** *Absolute Spearman rank correlation matrix and hierarchical dendrogram [18] across `22` Oxford predictors [2] (`24` pairs $|\rho| \ge .90$; `14/22` $\text{VIF} > 10$ [19]).*

Before auditing model explanations, our `10`-seed validation baseline confirms why leaky evaluations must be discarded (**Figure 2**, **Table 2**, **Table 3**; full tables in [`oxford_within_summary.csv`](tables/oxford_within_summary.csv) and [`sakar_within_summary.csv`](tables/sakar_within_summary.csv)). Ungrouped `naive_row` splitting [11–14] inflated Balanced Accuracy over clean `subject_wise` CV across every model (`10` seeds, $df = 9$) [36–38], adding `+5.59` (`MLP`, $p_{\text{Holm}} = .004$) to `+21.65 pp` (`HistGB`, $d_z = 7.43, p_{\text{Holm}} < .001$) on Oxford and `+3.96` (`SVM_RBF`, $d_z = 4.35$) to `+8.71 pp` (`HistGB`, $d_z = 5.11, p_{\text{Holm}} < .001$) on Sakar. Pre-split SMOTE [15, 25] added `+16.42–+33.17 pp` (Oxford) and `+20.67–+25.52 pp` (Sakar) inflation ($p_{\text{Holm}} < .001$) while suppressing `HistGB` calibration error (`ECE`) on Oxford to `.027` versus true clean-split **`ECE = .157`** [27]. Under clean participant grouping, subject-aggregated `HistGB` reached `68.1%` Balanced Accuracy (`.764` AUC; `MLP` weighted `71.7%` / `.828`) on Oxford and **`77.2%` Balanced Accuracy** (`.896` ROC-AUC; `+2.37 pp` weighted gain, $p_{\text{Holm}} = .023$) on Sakar [12, 13]. Critically, dropping `gender` (`753 → 752` pure acoustic predictors; [`sakar_gender_ablation.csv`](tables/sakar_gender_ablation.csv), **Figure 6C**) left Sakar subject-wise discrimination unaltered (`HistGB`: `74.8%` vs. `74.7%` BalAcc, `.895` AUC; `MLP`: `.825 → .840` AUC), confirming that subsequent XAI attributions probe genuine vocal acoustics rather than sex proxies [11, 16]. In external transfer over `16` shared predictors (**Figure 3**, [`cross_dataset_transfer.csv`](tables/cross_dataset_transfer.csv)), **Oxford → Sakar** collapsed at the fixed `0.50` cutoff (`0.0%` specificity; Balanced Accuracy `50.0%`, `95% CI [50.0%, 50.0%]`) despite `RandomForest` (`.721` AUC, `95% CI [.649, .787]`) and `HistGB` (`.705`, `[.630, .775]`) retaining ranking discrimination due to massive `PPE` scale shift ($\text{SMD} = +3.97$; `0.194` vs. `0.810`) [2, 4, 12], whereas **Sakar → Oxford** transferred above chance (`LogReg` `.802` strict AUC, `95% CI [.599, .953]`; `MLP` `.792` `[.615, .932]`; `RandomForest` `.781` `[.583, .948]`), with in-fold OOF Youden-$J$ calibration [28] raising `LogReg` subject Balanced Accuracy from `62.5%` (`[50.0%, 75.2%]`) to **`75.0%`** (`95% CI [56.2%, 91.7%]`; `75.0%` specificity `[37.5%, 100.0%]`), and `quantile` normalization reaching `.833` AUC (`[.609, .984]`; Youden `79.2%` `[62.5%, 91.7%]`) for `LogReg` and `.875` AUC (`[.719, .984]`) for `MLP`.

**Table 2.** *Prerequisite Oxford PD validation baselines and 10-bin ECE (`10`-seed means; `195` recordings, `32` subjects [1, 2, 12, 27, 34]).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** [30] | 82.9% / .927 / .064 | 76.7% / .889 / .083 | 67.6% / .741 / .172 | 71.2% / .728 / .166 | 64.8% / .743 / .211 |
| **RandomForest** [31] | 94.7% / .990 / .076 | 83.8% / .960 / .061 | 63.7% / .789 / .110 | 66.0% / .795 / .133 | 61.8% / .766 / .123 |
| **HistGB** [32] | 95.2% / .989 / .027 | 86.7% / .961 / .045 | 65.1% / .757 / .157 | 68.1% / .764 / .166 | 66.2% / .761 / .158 |
| **SVM_RBF** [30, 33] | 91.5% / .969 / .043 | 77.9% / .874 / .053 | 64.9% / .611 / .134 | 68.1% / .593 / .165 | 60.7% / .671 / .232 |
| **MLP** [30] | 84.0% / .915 / .112 | 66.9% / .790 / .157 | 61.3% / .718 / .152 | 63.1% / .740 / .181 | **69.1% / .794 / .195** *(Subj: 71.7% / .828)* |

**Table 3.** *Prerequisite Sakar PD validation baselines and 10-bin ECE (`10`-seed means; `756` recordings, `252` subjects [3, 4, 27, 34]).*

| Model | Pre-Split SMOTE (BalAcc / AUC / ECE) | Naive Row CV (BalAcc / AUC / ECE) | Subject-Wise CV (BalAcc / AUC / ECE) | Subject-Agg CV (BalAcc / AUC / ECE) | Sample-Weighted CV (BalAcc / AUC / ECE) |
|---|---:|---:|---:|---:|---:|
| **LogReg** [30] | 92.3% / .963 / .055 | 78.0% / .875 / .113 | 71.0% / .795 / .162 | 73.7% / .831 / .103 | 71.7% / .794 / .171 |
| **RandomForest** [31] | 94.4% / .987 / .132 | 77.8% / .940 / .095 | 70.7% / .840 / .048 | 71.3% / .855 / .071 | 72.3% / .844 / .072 |
| **HistGB** [32] | 96.1% / .993 / .027 | 81.8% / .954 / .052 | 73.1% / .877 / .085 | 74.8% / .895 / .083 | **75.6% / .877 / .072** *(Subj: 77.2% / .896)* |
| **SVM_RBF** [30, 33] | 93.6% / .982 / .029 | 74.1% / .883 / .041 | 70.2% / .805 / .041 | 70.7% / .824 / .049 | 71.5% / .797 / .176 |
| **MLP** [30] | 93.6% / .983 / .024 | 77.1% / .887 / .044 | 71.3% / .797 / .087 | 72.8% / .825 / .071 | 73.6% / .808 / .114 |

![](figures/fig1_leakage_inflation.png)

**Figure 2.** *Balanced Accuracy [34] and ROC-AUC across five validation regimes (`10` seeds; SD error bars), isolating clean subject-wise modeling prerequisites prior to XAI auditing [12, 13, 25].*

![](figures/fig5_cross_dataset_shift.png)

**Figure 3.** *(A) Subject-level cross-cohort ROC-AUC (`2,000`-resample subject-stratified `95%` bootstrap CIs) under strict `train_only`, `RobustScaler` [30], and `per_cohort` normalization; (B) cutoff shift recovery via OOF Youden-$J$ adaptation [28]; (C) inter-cohort feature shift driven by `PPE` (`SMD = +3.97`) [2, 4].*

### 3.2 Severe Multicollinearity Destabilizes Raw Feature SHAP Rankings Across Folds

Running quantitative XAI audits across **`K = 5` clean subject-wise seeds (`42–46`)** across all five classifiers reveals widespread instability in raw feature attribution rankings (**Table 4**, **Figure 4**; full tables in [`xai_audit_summary.csv`](tables/xai_audit_summary.csv) and [`xai_paired_tests.csv`](tables/xai_paired_tests.csv)). On collinear `22`-feature Oxford, `LogReg` exhibits severe cross-fold ranking volatility ($\rho = .284 \pm .070$, Top-5 Jaccard `.344`) as linear weights jump unpredictably among redundant jitter and shimmer ratios ($\text{VIF} > 10^6$) [2, 18, 19]; tree and neural learners fair only moderately (`RandomForest` $\rho = .517 \pm .028$; `MLP` $\rho = .611 \pm .143$; `HistGB` $\rho = .620 \pm .031$; `SVM_RBF` $\rho = .709 \pm .045$). In `753`-dimensional Sakar, where `4,441` correlated feature pairs compete simultaneously, raw SHAP stability stays weak across every model (`HistGB` $\rho = .402 \pm .016$, `MLP` $.485 \pm .043$, `LogReg` $.514 \pm .015$, `RandomForest` $.534 \pm .020$, `SVM_RBF` $.619 \pm .044$), and Top-5 raw feature Jaccard agreement drops to **`.044`** (`MLP`), **`.049`** (`SVM_RBF`), and **`.092`** (`LogReg`). Single-split feature ranking plots on these cohorts [7–9, 14] therefore select volatile representatives out of large equivalence classes rather than stable individual biomarkers [18, 20].

**Table 4.** *Multi-seed quantitative XAI stability (`K = 5`), multi-metric causal faithfulness (`Excess AOPC` [22, 23]), SHAP–LIME concordance [5, 6], and Adebayo randomization sanity checks [21].*

| Dataset | Model | Raw $\rho$ (Mean±SD) | Cluster $\rho$ [18] | Family $\rho$ (Mean±SD, Jacc.) [5, 24] | Del / MedDel / Ins / GrpDel AOPC [22, 23] | LIME Del ($\tau$, Top-5 Ov.) [6] | Sanity: Trained vs. RandSHAP ($\rho$) [21] |
|---|---|---:|---:|---:|---|---|---|
| **Oxford** | `LogReg` | .284±.070 | .377 | **.573±.147**\* (.568) | `+.320 / +.315 / +.170 / +.190` | `+.274` (.424, 64.3%) | `+.478` vs. `-.068` (.590) |
| **Oxford** | `RandomForest` | .517±.028 | .678\* | **.705±.073**\*\* (.644) | `+.082 / +.091 / +.085 / +.078` | `+.065` (.389, 63.5%) | `+.039` vs. `+.024` (.107) |
| **Oxford** | `HistGB` | .620±.031 | .568 | .642±.092 (.590) | `+.115 / +.128 / +.086 / +.058` | `+.096` (.417, 69.1%) | `+.044` vs. `+.012` (.298) |
| **Oxford** | `SVM_RBF` | .709±.045 | .493 | .689±.143 (.780) | `+.116 / +.115 / +.088 / +.090` | `+.099` (.337, 60.3%) | `+.094` vs. `-.012` (.018) |
| **Oxford** | `MLP` | .611±.143 | .637 | .674±.212 (.698) | `+.095 / +.093 / +.087 / +.059` | `+.075` (.338, 57.7%) | `+.098` vs. `+.100` (.957) |
| **Sakar** | `LogReg` | .514±.015 | .571\*\* | **.857±.027**\*\*\* (.700) | `+.370 / +.391 / +.163 / +.274` | `+.021` (.020, 2.3%) | `+.424` vs. `-.0001` (.385) |
| **Sakar** | `RandomForest` | .534±.020 | .728 | **.864±.049**\*\*\* (1.00) | `+.034 / +.029 / +.031 / +.091` | `+.005` (.015, 4.9%) | `+.041` vs. `-.0002` (-.174) |
| **Sakar** | `HistGB` | .402±.016 | .576 | **.891±.026**\*\*\* (.850) | `+.141 / +.151 / +.037 / +.109` | `+.026` (.020, 17.0%) | `+.155` vs. `-.0026` (.126) |
| **Sakar** | `SVM_RBF` | .619±.044 | .651 | **.924±.044**\*\*\* (.960) | `+.047 / +.051 / +.038 / +.093` | `+.007` (.026, 3.9%) | `+.047` vs. `-.0155` (.510) |
| **Sakar** | `MLP` | .485±.043 | .590\* | **.882±.034**\*\*\* (1.00) | `+.126 / +.133 / +.204 / +.207` | `+.008` (.011, 1.9%) | `+.073` vs. `+.040` (.550) |

> *Note:* Holm–Bonferroni [29] superiority over raw feature fold stability (`df = 4`): `*` $p_{\text{Holm}} < .05$, `**` $p_{\text{Holm}} < .01$, `***` $p_{\text{Holm}} \le 2.1 \times 10^{-5}$.

![](figures/fig3_xai_stability_comparison.png)

**Figure 4.** *Multi-seed (`K = 5`, mean ± SD) SHAP fold rank stability [5, 24] across raw predictors, hierarchical correlation clusters [18], and physiological vocal families.*

### 3.3 High-Dimensional LIME Collapse vs. Multi-Metric SHAP Faithfulness

Contrasting perturbation faithfulness across `22` vs. `753` dimensions exposes a sharp algorithmic divergence between LIME [6] and SHAP [5, 24] (**Figure 5**, **Figure 6A**, **Table 4**). On `22`-feature Oxford, LIME shows positive deletion excess AOPC (`+.065` `RandomForest` to `+.274` `LogReg`) alongside moderate instance-level concordance with SHAP ($\tau = .337–.424$, `57.7%–69.1%` Top-5 overlap). On `753`-feature Sakar, local linear surrogate LIME collapses across all five architectures: deletion AOPC excess drops nearly to random masking (`+.005` `RandomForest`, `+.007` `SVM_RBF`, `+.008` `MLP`, `+.021` `LogReg`, `+.026` `HistGB`), insertion AOPC drops to `+.008–+.026`, and instance-level Kendall concordance with SHAP falls near zero ($\tau = .011–.026$; `1.9%–17.0%` Top-5 overlap), invalidating high-dimensional visual LIME charts [8, 9, 14]. Across the exact same test partitions, SHAP maintains clear causal fidelity over `3` random baseline permutations across all metrics [22, 23]: standard zero-mean Deletion AOPC (`+.034–+.370`), Median-Mask Deletion AOPC (`+.029–+.391`), Insertion AOPC (`+.031–+.204`), and Grouped Family Deletion AOPC (`+.091` `RandomForest` to `+.274` `LogReg`).

![](figures/fig4_faithfulness_deletion_aopc.png)

**Figure 5.** *Stepwise probability drop over top-`10` attributed features masked to training means relative to random deletion baselines [22, 23].*

![](figures/fig6_faithfulness_sanity_and_gender.png)

**Figure 6.** *(A) 5-model mean excess AOPC for standard Deletion [22], Insertion [23], and Grouped Family Deletion; (B) Adebayo label-randomization sanity check [21] comparing trained SHAP against randomized-label SHAP deleted from trained models; (C) Sakar gender confounder ablation (`753` vs. `752` features) [16].*

### 3.4 Grouped Shapley Remediation and Adebayo Label-Randomization Sanity Checks

Aggregating raw Shapley values inside physiological acoustic families [5, 24] cures collinear fold instability cleanly on high-dimensional Sakar (**Figure 4**, **Table 4**). Across all five model families (`df = 4`) [29, 36], family-level Spearman fold stability rises from `.402–.619` (raw) to **`ρ = .857–.924`**: `LogReg` ($+.343, d_z = 16.15, p_{\text{Holm}} = 1.05 \times 10^{-5}$), `RandomForest` ($+.330, d_z = 11.05, p_{\text{Holm}} = 2.08 \times 10^{-5}$, Top-3 Jaccard `1.000`), `HistGB` ($+.490, d_z = 26.11, p_{\text{Holm}} = 2.58 \times 10^{-6}$), `SVM_RBF` ($+.304, d_z = 18.43, p_{\text{Holm}} = 8.28 \times 10^{-6}$), and `MLP` ($+.397, d_z = 12.29, p_{\text{Holm}} = 2.08 \times 10^{-5}$, Top-3 Jaccard `1.000`). All five classifiers agree unanimously on the top three Sakar physiological domains—**`TQWT_Wavelet`**, **`MFCC_Spectral`**, and **`DWT_Wavelet`** [4]. On `32`-subject Oxford, physiological grouping statistically stabilizes `LogReg` (`.284 → .573`, $p_{\text{Holm}} = .024, d_z = 2.37$) and `RandomForest` (`.517 → .705`, $p_{\text{Holm}} = .008, d_z = 3.43$; cluster grouping also significant at $p_{\text{Holm}} = .032$), nominating **`Nonlinear_F0_Spread`** (`PPE`, `spread1`, `spread2`) and **`Fundamental_Freq`** [2] across `LogReg`, `RandomForest`, `HistGB`, and `SVM_RBF`.

Finally, Adebayo label-randomization controls [21] distinguish genuinely label-coupled attributions from structural covariance artifacts (**Figure 6B**). When trained models are masked using SHAP extracted from models fit on randomly permuted targets, deletion excess AOPC collapses at or below zero across four Sakar architectures (`LogReg` `+.424 → -.0001`; `HistGB` `+.155 → -.0026`; `RandomForest` `+.041 → -.0002`; `SVM_RBF` `+.047 → -.0155`), with `Sakar MLP` dropping from `+.073` to `+.040`. On `32`-subject Oxford, `LogReg` (`+.478 → -.068`), `HistGB` (`+.044 → +.012`), and `SVM_RBF` (`+.094 → -.012`, rank $\rho = .018$) drop sharply, whereas `Oxford MLP` preserves essentially unchanged deletion drop (`+.098` trained vs. `+.100` randomized-label) and near-identical global rank ordering ($\rho = .957$).

---

## 4. Discussion

### 4.1 Why Visual Post-Hoc XAI Charts Mislead in Correlated Voice Features

Our `K = 5` multi-seed results explain the validation gap documented by Rettori et al. [9]. When correlated shimmer ($\text{VIF} = 1.51 \times 10^7$), jitter ($\text{VIF} = 1.40 \times 10^6$) [2, 19], and adjacent wavelet entropy features ($\rho > .9999$) [4] coexist, marginal Shapley and linear estimators divide predictive credit arbitrarily across collinear clones from fold to fold [18, 20]. As a result, single-split SHAP bar plots highlight unstable exemplar columns—producing Top-5 raw Jaccard overlap of just `4.4%` (`MLP`) and `4.9%` (`SVM_RBF`) on Sakar—even when model discrimination (`ROC-AUC = .805–.896`) appears healthy. Publishing single-fold feature rankings as discrete clinical biomarkers [7, 8] therefore risks reporting sample-split noise rather than reproducible speech pathology [9].

### 4.2 High-Dimensional LIME Collapse vs. Additive Grouped Shapley Remediation

Comparing explainer behavior across `22` vs. `753` acoustic features reveals why explainer choice matters clinically. Local sparse linear surrogates (`LIME`) [6] fail structurally at `p = 753`: fitting local perturbations over hundreds of strongly collinear acoustic axes drops deletion AOPC excess (`+.005–+.026`) near zero and yields rank agreement ($\tau \le .026$) near noise relative to SHAP, warning directly against visual LIME explanations in high-dimensional speech pipelines [8, 14]. Conversely, SHAP retains bidirectional causal faithfulness across standard Deletion [22], Median-Mask Deletion, Insertion [23], and Grouped Family Deletion, while additive physiological-family summation [5, 24] eliminates single-feature collinear drift (`ρ = .857–.924` across all 5 architectures on Sakar, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$). Grouping attributions along acoustic signal families stabilizes cross-fold interpretations without surrogate approximations [20] and enables cross-architecture consensus (`TQWT_Wavelet`, `MFCC_Spectral`, `DWT_Wavelet`).

### 4.3 Small-Sample Neural Saliency Invariance and Sanity Controls

The `Oxford MLP` randomization result highlights a distinct diagnostic pitfall missed by stability and deletion metrics alone [21]. On small correlated tabular folds (`n ≈ 150` training rows, `p = 22`), an early-stopped MLP retains sensitivity to high-leverage correlated feature directions even when outcome labels are completely randomized, causing randomized-label SHAP rankings ($\rho = .957$ with true rankings) to trigger identical deletion AOPC (`+.100` vs. `+.098`). Deletion curves test sensitivity to *model output dependence* on perturbed coordinates; only explicit label-randomization controls verify whether those coordinates track *clinical target signal* rather than regularized input variance geometry [21].

### 4.4 Predictive Leakage and Covariate Shift as Prerequisite XAI Guardrails

In alignment with prior predictive reproducibility findings [12–14, 16], our `10`-seed validation baseline reinforces why quantitative XAI cannot be separated from clean data splitting [10, 11]. Evaluating explainers on recording-level (`naive_row`) or `naive_presplit_smote` [15, 25] pipelines audits models that rely on speaker identity memorization and disguised `.027` calibration error [27], while removing Sakar's `gender` variable (`74.7%` vs. `74.8%`) rules out demographic shortcutting [16]. Under cross-cohort deployment (**Figure 3**), disparate `PPE` extraction scaling ($\text{SMD} = +3.97$) [2, 4, 12] shows that even models retaining ranking signal (`.705–.721` AUC, `95% CI [.630, .787]`) fail fixed probability cutoffs without OOF Youden-$J$ calibration [28] or distribution alignment [12–14, 17].

### 4.5 Limitations

Oxford comprises only `32` unique participants (`8` healthy controls) [1, 12], amplifying fold-to-fold control variance (`1–2` controls per fold), widening `Sakar → Oxford` external transfer `95%` bootstrap intervals (`LogReg` `.802` AUC `[.599, .953]`; Youden BalAcc `75.0%` `[56.2%, 91.7%]`), and reducing paired power across `K = 5` XAI tests relative to `252`-subject Sakar [3]. Both Deletion [22] and Insertion [23] AOPC evaluations mask standardized features using marginal mean (`0.0`) or median substitution rather than conditional in-manifold imputation [20], though Grouped Family Deletion partially counters single-feature off-manifold masking. Both public cohorts provide pre-extracted sustained-vowel summary tables rather than raw continuous conversational speech waveforms or prospective multi-site follow-up [15, 17].

---

## 5. Conclusion

Post-hoc clinical voice explanations cannot be validated by inspecting isolated summary plots or leaky accuracy scores [9, 12]. Controlling participant leakage (`StratifiedGroupKFold`), confirming `gender` independence (`752`-feature Sakar ablation), and isolating external scale shifts (`PPE` $\text{SMD} = +3.97$) as prerequisite modeling guardrails, our multi-seed XAI audit exposes three concrete failures: severe raw SHAP fold instability under collinearity (`ρ` down to `.284`; Top-5 Sakar Jaccard `.044`), high-dimensional LIME causal breakdown on `753` predictors ($\tau = .011–.026$; AOPC `+.005–+.026`), and small-sample neural randomization invariance (`Oxford MLP` $\rho = .957$). Summing exact Shapley values within physiological vocal families stabilizes biomarker rankings across all five architectures on Sakar (`ρ = .857–.924`, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$) while preserving causal deletion faithfulness [5, 22–24, 29].

Clinical speech XAI studies should pair participant-disjoint validation [12, 13, 30] and subject-aggregated calibration (`ECE`, Brier, MCC, Balanced Accuracy) [26, 27, 34, 35] with **multi-seed fold stability, Deletion/Insertion/Grouped AOPC faithfulness, Adebayo label-randomization controls [21–23], and physiological-family Shapley reporting [5, 20, 24]**.

---

## Data and Code Availability

All benchmark pipelines, SHA-256 dataset verifiers, `K = 5` multi-seed XAI evaluators, `600`-DPI and vector (`.pdf`/`.svg`) figure generators, executed walkthrough notebooks, curated tables, and `14` automated pytest leakage/XAI CI tests are openly available at [`github.com/wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics) (`v1.1.0`, MIT License). Original raw datasets remain permanently archived at the UCI Machine Learning Repository under DOIs [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) [1] and [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) [3].

---

## Declarations

### Ethical Approval and Consent to Participate

This study performs secondary computational analysis strictly on two de-identified, publicly archived sustained-vowel speech benchmark datasets hosted by the UCI Machine Learning Repository (`Oxford PD`, DOI `10.24432/C59C74` [1], `CC BY 4.0`; `Sakar PD`, DOI `10.24432/C5MS4X` [3]). No new human participant recruitment, clinical intervention, or access to identifiable private health records occurred; original institutional ethical approvals and participant consent were obtained by the respective dataset authors [2, 4], making secondary computational re-analysis exempt from separate ethical board review.

### CRediT Authorship Contribution Statement

**Wasim Hezam:** Conceptualization, Data Curation, Formal Analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – Original Draft, Writing – Review & Editing.

### Funding

This research received no specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

### Competing Interests

The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

### Generative AI Disclosure

During the preparation of this work, the author used AI-assisted software tooling to accelerate automated regression-test scaffolding and copy-editing refinement. After using these tools, the author independently audited all statistical code, verified every numerical output against cached benchmark tables and cited DOIs, and takes full responsibility for the integrity and content of the publication.

---

## Reporting Guideline Adherence (TRIPOD+AI)

This study adheres to the **TRIPOD+AI (2024)** reporting guideline for clinical prediction and explainable machine learning studies (**Table 5**) [39].

**Table 5.** *Summary mapping of study reporting elements to TRIPOD+AI [39] domains.*

| TRIPOD+AI Domain | Study Implementation & Location |
|---|---|
| **Title, Abstract & Open Science** | Structured XAI objectives, sample sizes, uncertainty bounds, and public MIT code/data archive (**Title**, **Abstract**, **Data & Code Availability**) |
| **Data Sources & Subject IDs** | Raw SHA-256 dataset verification, resolution of `32` distinct Oxford subject IDs vs. `195` recordings, and zero missingness (**Section 2.1**, **Table 1**) |
| **Predictors & Collinearity** | `22` vs. `753`/`752` predictor definitions, correlation clustering, VIF profiling, and `16`-feature transfer harmonization (**Section 2.2**, **Figure 1**) |
| **Leakage Guards & Analytical Design** | `StratifiedGroupKFold`, in-fold scaling/`SMOTE`, automated `pytest` invariance checks, and `10` baseline / `K = 5` XAI audit seeds (**Section 2.3**, **2.5**) |
| **Model Calibration & Metrics** | Discrimination (`ROC-AUC`, `PR-AUC`, `BalAcc`, `MCC`), calibration (`Brier`, `10`-bin `ECE`), and train-only `Youden-J` cutoffs (**Section 2.4**, **Table 2–3**) |
| **Fairness & External Validation** | `Sakar` `gender` removal (`753 → 752`) and bidirectional transfer (`Oxford ↔ Sakar`) with `2,000`-resample `95%` bootstrap CIs (**Section 3.1**, **Figure 3**, **6C**) |
| **Post-Hoc XAI & Statistical Testing** | Multi-seed stability, bidirectional AOPC (`Deletion`, `Median`, `Insertion`, `Grouped`), randomization sanity, and `Holm–Bonferroni` tests (**Section 2.5–2.6**, **Table 4**) |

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

[39] Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., Ghassemi, M., Liu, X., Reitsma, J. B., van Smeden, M., Boulesteix, A.-L., Camaradou, J. C., Celi, L. A., Denaxas, S., Denniston, A. K., Glocker, B., Golub, R. M., Harvey, H., Heinze, G., ... Logullo, P. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
