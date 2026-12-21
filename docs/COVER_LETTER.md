# Submission Cover Letter

**Date:** December 21, 2026  
**Corresponding Author:** Wasim Hezam  
**Affiliation:** Department of Computer Science, Taiz University, Taiz, Yemen  
**Email:** wasimhezam@gmail.com  

To the Editorial Board,  
*Biomedical Signal Processing and Control* (Elsevier)

**Manuscript Title:** *Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics*

Dear Editor-in-Chief,

Please consider our original research manuscript for publication in *Biomedical Signal Processing and Control*.

While recent reproducibility audits on public Parkinson's disease (PD) sustained-vowel cohorts have established how repeated-recording data leakage inflates classifier accuracy, quantitative validation of **explainable artificial intelligence (XAI)** remains largely absent from this literature. Recent scoping reviews indicate that clinical voice biomarker studies rely overwhelmingly on single-split SHAP or LIME bar plots without measuring cross-fold rank stability, causal perturbation faithfulness, or label-randomization sensitivity. Addressing this gap directly, our study enforces participant-disjoint evaluation (`StratifiedGroupKFold`), `gender` confounder ablation (`753` vs. `752` pure acoustic predictors), and external calibration (`2,000`-resample subject-stratified bootstrap confidence intervals and strictly train-only out-of-fold Youden-*J* adaptation) strictly as our prerequisite clean validation baseline, focusing our primary empirical investigation on **why post-hoc voice explanations break under acoustic multicollinearity and high dimensionality**.

Across **Oxford PD** (`195` recordings, `32` verified subject identifiers, `22` predictors) and **Sakar PD** (`756` recordings, `252` subjects, `753` predictors), multi-seed XAI auditing across five classifier architectures (`LogReg`, `RandomForest`, `HistGB`, calibrated `SVM_RBF`, and `MLP`) establishes four concrete findings directly relevant to biomedical acoustic modeling:

1. **Collinear Raw SHAP Instability:** Strong MDVP jitter/shimmer and TQWT wavelet redundancy (`24` Oxford pairs with $|\rho| \ge .90$, VIF up to $1.51 \times 10^7$; `4,441` Sakar pairs) drives severe fold-to-fold raw SHAP rank drift (`ρ = .284–.709` on Oxford; `.402–.619` on Sakar; Top-5 Sakar Jaccard as low as `.044`).
2. **High-Dimensional LIME Failure:** Scaling from `22` to `753` speech descriptors causes LIME surrogates to collapse causally ($\tau = .011–.026$ against SHAP; deletion excess AOPC `+.005–+.026`), whereas SHAP retains consistent positive excess across Deletion, Median-Mask Deletion, Insertion, and Grouped Deletion AOPC.
3. **Physiological-Family Shapley Remediation:** Exploiting Shapley additivity within physiological vocal families (`TQWT_Wavelet`, `MFCC_Spectral`, `DWT_Wavelet`) significantly stabilizes Sakar cross-fold rank ordering across **all five classifier architectures** (`ρ = .857–.924`, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$).
4. **Randomization Sanity Failures in Small-Sample Neural Models:** Adebayo label-randomization controls collapse attributions on all core Sakar classifiers yet reveal target-insensitive covariance capture in small-sample `Oxford MLP` (`ρ = .957`; deletion excess `+.098` trained vs. `+.100` randomized-label).

We confirm that this manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. The author declares no competing financial or personal interests, and secondary computational evaluation was performed exclusively on de-identified, publicly archived UCI datasets. All source code, SHA-256 dataset verification checks, summary statistical tables, `600`-DPI raster and editable vector figures, and `14` automated CI tests are openly available under the MIT License in compliance with `TRIPOD+AI` reporting guidelines. Separate anonymized manuscript and title-page files are uploaded to facilitate double-anonymized peer review under the journal's standard subscription publishing option.

Thank you for your consideration and editorial time.

Sincerely,

**Wasim Hezam**

Department of Computer Science, Taiz University, Taiz, Yemen

Email: wasimhezam@gmail.com

Repository: [`github.com/wasimhezam/pd_xai_voice_diagnostics`](https://github.com/wasimhezam/pd_xai_voice_diagnostics)
