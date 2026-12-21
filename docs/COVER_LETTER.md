# Submission Cover Letter

**Date:** December 21, 2026  
**Corresponding Author:** Wasim Hezam  
**Affiliation:** Department of Computer Science, Taiz University, Taiz, Yemen  
**Email:** wasimhezam@gmail.com  

To the Editorial Board,  
*Biomedical Signal Processing and Control* (Elsevier)  
*(Alternative targets documented in `SUBMISSION_PACKAGE.md`: Applied Soft Computing; BMC Medical Informatics and Decision Making)*

**Manuscript Title:** *Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics*

Dear Editor-in-Chief,

Please consider the accompanying original research manuscript for publication in *Biomedical Signal Processing and Control*. *(If submitting to Applied Soft Computing or BMC Medical Informatics and Decision Making, update the journal name above and select the route-specific paragraph in `SUBMISSION_PACKAGE.md`.)*

Although recent reproducibility studies on public UCI Parkinson's disease (PD) voice cohorts have documented how repeated-recording leakage inflates predictive accuracy, quantitative evaluation of **explainable artificial intelligence (XAI)** remains rare: recent scoping evidence indicates that clinical voice biomarker studies rely overwhelmingly on single-split SHAP or LIME bar plots without assessing cross-fold rank stability, causal perturbation faithfulness, or label-randomization sensitivity. Addressing this gap directly, we treat participant-disjoint evaluation (`StratifiedGroupKFold`), `gender` confounder ablation (`753` vs. `752` pure acoustic predictors), and cross-cohort calibration (`2,000`-resample subject-stratified bootstrap CIs and out-of-fold Youden-*J* adaptation) strictly as our clean validation baseline, focusing our primary empirical investigation on **why post-hoc voice explanations fail under strong acoustic collinearity and high dimensionality**.

Across **Oxford PD** (`195` recordings, `32` verified subject identifiers, `22` predictors) and **Sakar PD** (`756` recordings, `252` subjects, `753` predictors), multi-seed auditing across five diverse classifiers (`LogReg`, `RandomForest`, `HistGB`, calibrated `SVM_RBF`, and `MLP`) establishes four actionable findings for biomedical signal processing:

1. **Collinear Raw SHAP Volatility:** Strong MDVP jitter/shimmer and TQWT wavelet coupling (`24` Oxford pairs with $|\rho| \ge .90$, VIF up to $1.51 \times 10^7$; `4,441` Sakar pairs) drives cross-fold raw SHAP instability (`ρ = .284–.709` on Oxford; `.402–.619` on Sakar; Top-5 Sakar Jaccard as low as `.044`).
2. **High-Dimensional LIME Breakdown:** Scaling from `22` to `753` speech features causes LIME to collapse causally ($\tau = .011–.026$ against SHAP; deletion excess AOPC `+.005–+.026`), whereas SHAP retains consistent positive excess across Deletion, Median-Mask Deletion, Insertion, and Grouped Deletion AOPC.
3. **Physiological-Family Shapley Remediation:** Leveraging Shapley additivity within acoustic signal domains (`TQWT_Wavelet`, `MFCC_Spectral`, `DWT_Wavelet`) significantly elevates Sakar cross-fold stability across **all five classifier architectures** to `ρ = .857–.924` ($p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$).
4. **Randomization Sanity Failures in Small-Sample Neural Models:** Adebayo label-randomization controls collapse attributions on all core Sakar learners yet expose target-insensitive variance capture in small-sample `Oxford MLP` (`ρ = .957`; deletion excess `+.098` trained vs. `+.100` randomized-label).

This manuscript has not been published elsewhere and is not under simultaneous consideration by any other journal. There are no conflicts of interest to disclose, and all code, SHA-256 dataset verification checks, statistical tables, `600`-DPI raster and editable vector figures, and `14` automated CI tests are provided openly under the MIT License (`TRIPOD+AI` aligned). Separate anonymized manuscript and title-page files are included to support double-anonymized peer review. *(Publishing Option: Subscription route — no publication fee — or Research4Life Group A waiver if an open-access journal such as BMC Medical Informatics and Decision Making is selected.)*

Thank you for your time and consideration.

Sincerely,

**Wasim Hezam**

Department of Computer Science, Taiz University, Taiz, Yemen

Email: wasimhezam@gmail.com

Repository: [`github.com/wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)
