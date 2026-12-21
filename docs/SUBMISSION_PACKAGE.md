# Journal Submission Package & Editorial Checklist

**Manuscript:** *Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics*

---

## 1. Recommended Target Journals (Live Policy & Fee Comparison)

| Priority | Journal (Publisher) | Typical JIF / Indexing | Peer-Review Policy | Fee / Waiver Fit for **Taiz University, Yemen** | Abstract Rule | Highlights Rule |
|---|---|---|---|---|---|---|
| **1 (Best Overall)** | ***Biomedical Signal Processing and Control*** (Elsevier) | JIF **~5.7** (Q1 Scopus / Q1–Q2 WoS Biomed. Eng.; home of Briscoe et al. `[16]`) | **Double-Anonymized** track (requires separate Title Page + Blinded Manuscript) | **Zero fee ($0)** via traditional **Subscription** route *(Hybrid OA ~USD 2,980)* | Unstructured **< 250 words** (`TECHNICAL_REPORT.md` already `< 245` words) | **3–5 bullets, max 85 chars each** (incl. spaces) |
| **2 (Top Q1 AI Scope)** | ***Applied Soft Computing*** (Elsevier) | JIF **~7.8** (Q1 CS-AI & Interdisciplinary; home of Sakar et al. `[4]`) | Single-anonymized default (double-blind option per track) | **Zero fee ($0)** via traditional **Subscription** route *(Hybrid OA optional)* | Unstructured **< 250 words** (compliant) | **3–5 bullets, max 85 chars each** (incl. spaces) |
| **3 (Fastest Gold OA)** | ***BMC Medical Informatics and Decision Making*** (Springer Nature) | JIF **~5.5** (Q1 CiteScore CS Apps / Medical Informatics) | **Transparent Peer Review** (reports published alongside accepted articles) | **100% APC Waiver** eligible (**Yemen = Research4Life Group A low-income country** — **MUST request at initial submission**) | Structured **<= 350 words** (`Background / Methods / Results / Conclusions`; Section 4 below) | Not required |

> **Important Waiver Timing Rule (BMC / Springer Nature / PLOS ONE / Scientific Reports):**  
> Yemen is listed under **Research4Life Group A** (low-income economies), making single/corresponding author **Wasim Hezam (Taiz University, Taiz, Yemen)** eligible for a **100% full APC waiver** on gold Open Access journals (*BMC Medical Informatics and Decision Making*, *Scientific Reports*, and unfunded *PLOS ONE* submissions). **Always request the waiver inside the submission portal during initial submission**; publishers generally decline retroactive post-acceptance requests.

---

## 2. Elsevier Submission Highlights (Ready to Paste; All <= 85 Characters)

1. `Acoustic collinearity drives severe cross-fold SHAP instability (rho = .284-.709).` *(82 chars)*
2. `LIME collapses causally on 753 voice features (tau <= .026; deletion AOPC <= .026).` *(83 chars)*
3. `Vocal-family Shapley grouping lifts Sakar stability to rho=.86-.92 across 5 models.` *(83 chars)*
4. `Adebayo randomization exposes target-insensitive covariance in Oxford MLP (rho=.957).` *(85 chars)*
5. `Subject-disjoint baselines and 2,000-boot transfer CIs isolate shift and leakage.` *(81 chars)*

---

## 3. Structured Abstract (<= 350 Words — For *BMC MIDM* / *AI in Medicine*)

**Background:** Post-hoc explainable artificial intelligence (XAI) methods such as SHAP and LIME are routinely used to interpret machine learning models trained on Parkinson's disease (PD) voice cohorts, yet scoping reviews reveal that clinical studies depend predominantly on single-split visual bar charts without quantifying cross-fold stability, causal faithfulness, or label-randomization sensitivity. Building atop clean participant-disjoint baselines that eliminate speaker memorization and demographic confounding, we evaluate why post-hoc voice explanations fail under strong acoustic multicollinearity and high dimensionality.

**Methods:** On two SHA-256-verified UCI cohorts—Oxford PD (`195` recordings, `32` verified subject IDs, `22` features) and Sakar PD (`756` recordings, `252` subjects, `753` features plus `752`-feature acoustics-only gender ablation)—we enforce five-fold `StratifiedGroupKFold` validation across `10` baseline seeds and `K = 5` XAI audit seeds spanning `LogReg`, `RandomForest`, `HistGB`, calibrated `SVM_RBF`, and `MLP`. Cross-cohort transfer (`Oxford ↔ Sakar`) is quantified with `2,000` class-stratified subject bootstrap resamples and train-only out-of-fold Youden-$J$ calibration. XAI validity is tested using multi-seed fold rank correlation, SHAP–LIME Kendall $\tau$, bidirectional perturbation faithfulness (Deletion, Median-Mask Deletion, Insertion, and Grouped AOPC over random baselines), additive physiological-family Shapley grouping, and Adebayo label-randomization sanity controls adjusted via Holm–Bonferroni tests.

**Results:** Both cohorts exhibit severe multicollinearity (`24` Oxford pairs $|\rho| \ge .90$, VIF up to `1.51e7`; `4,441` Sakar pairs), causing raw SHAP instability across folds (`ρ = .284–.709` Oxford; `.402–.619` Sakar; Top-5 Sakar Jaccard `.044`). At `753` features, LIME fails causally ($\tau = .011–.026$; deletion AOPC `+.005–+.026`), whereas SHAP retains consistent positive excess across all perturbation curves. Physiological vocal-family summation stabilizes Sakar cross-fold SHAP rankings across all five architectures (`ρ = .857–.924`, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$). Label randomization collapses core Sakar attributions (`<= 0` AOPC) yet leaves small-sample `Oxford MLP` saliency largely unchanged (`ρ = .957`, `+.098` trained vs. `+.100` randomized).

**Conclusions:** Trustworthy clinical speech XAI requires participant-disjoint validation paired with multi-seed stability checks, bidirectional perturbation faithfulness, physiological Shapley grouping, and randomization sanity controls.

---

## 4. Upload File Checklist (Ready in Repository)

| Upload Field (Editorial Manager / Submission System) | Ready File Path | Notes |
|---|---|---|
| **Cover Letter** | `docs/COVER_LETTER.docx` *(or `.pdf`)* | Tailored to *Biomedical Signal Processing and Control*; switch header line for Option 2 or 3 |
| **Title Page (Double-Blind Journals)** | `docs/TITLE_PAGE.docx` | Contains Author, Taiz University Affiliation, CRediT, Ethics, Competing Interests, Funding, AI Disclosure, Repo URL |
| **Anonymized Manuscript (Double-Blind)** | `docs/TECHNICAL_REPORT_BLINDED.docx` *(or `.pdf`)* | Scrubbed text + stripped `docProps/{core,app}.xml` metadata (`0` leaks verified) |
| **Camera-Ready Manuscript (Single-Blind / Open / Preprint)** | `docs/TECHNICAL_REPORT.docx` *(or `.pdf`)* | Complete `19`-page Times New Roman `12 pt`, `1.5` line spacing, justified body, `10 pt` `[1]–[39]` refs |
| **Highlights (Elsevier Upload)** | Text lines in **Section 2** above | All `5` bullets strictly verified `<= 85` characters |
| **High-Res & Vector Figures** | `docs/figures/vector/fig1–fig6.{pdf,svg}` & `docs/figures/fig1–fig6.png` | `600`-DPI `.png` plus TrueType editable `.pdf`/`.svg` vector masters |
| **Reporting Checklist Evidence** | `Table 5` inside manuscript (`TRIPOD+AI`) | Maps every cohort, split guard, metric, bootstrap CI, XAI check, and code artifact |
