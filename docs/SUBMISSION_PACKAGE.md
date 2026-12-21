# Journal Submission Package & Step-by-Step Portal Guide

**Manuscript:** *Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics*  
**Author & Affiliation:** Wasim Hezam · Department of Computer Science, Taiz University, Taiz, Yemen · `wasimhezam@gmail.com`

---

## 1. Recommended Target Journals (Verified Policy & Fee Comparison)

| Priority | Journal (Publisher) | Typical JIF / Indexing | Peer-Review Policy | Cost / Waiver for **Taiz University, Yemen** | Abstract Rule | Highlights Rule |
|---|---|---|---|---|---|---|
| **1 (Primary Target)** | ***Biomedical Signal Processing and Control*** (Elsevier) | WoS JIF **~5.7** (Q1 Scopus / Q1–Q2 WoS Biomed. Eng.; recent PD voice venue `[16]`) | **Double-Anonymized** track (Title Page separate + Blinded Manuscript with line numbers) | **$0** via **Subscription** publishing *(Hybrid OA ~USD 2,980 optional)* | Unstructured **< 250 words** (`242` words ready) | **3–5 bullets, max 85 chars each** (`HIGHLIGHTS.docx` ready) |
| **2 (Q1 AI Track)** | ***Applied Soft Computing*** (Elsevier) | WoS JIF **~7.8** (Q1 CS-AI & Interdisciplinary; Sakar et al. `[4]` venue) | Single-anonymized default (double-blind option if selected per track) | **$0** via **Subscription** publishing | Unstructured **< 250 words** (`242` words ready) | **3–5 bullets, max 85 chars each** (`HIGHLIGHTS.docx` ready) |
| **3 (Gold OA Waiver)** | ***BMC Medical Informatics and Decision Making*** (Springer Nature) | WoS JIF **~5.5** (Q1 CiteScore CS Apps / Medical Informatics) | **Transparent Peer Review** (reports published alongside accepted paper) | **100% Full APC Waiver** (**Yemen = Research4Life Group A** — **request at initial submission**) | Structured **<= 350 words** (`Section 3` below, `313` words) | Not required |

> **Critical Research4Life Group A Waiver Rule (BMC / Springer Nature / PLOS ONE / Scientific Reports):**  
> Because Taiz University is in **Yemen (Research4Life Group A low-income country)** and this study has no external funding, you qualify for a **100% full APC waiver** on gold Open Access journals (*BMC Medical Informatics and Decision Making*, *Scientific Reports*, *PLOS ONE*). **Always select/request the country APC waiver inside the portal before finalizing initial submission**; retroactive post-acceptance requests are typically declined.

---

## 2. Elsevier Submission Highlights (Ready in `docs/HIGHLIGHTS.docx`)

Each bullet is programmatically verified `<= 85` characters including spaces:

1. `Acoustic collinearity drives severe cross-fold SHAP instability (rho = .284-.709).` *(82 chars)*
2. `LIME collapses causally on 753 voice features (tau <= .026; deletion AOPC <= .026).` *(83 chars)*
3. `Vocal-family Shapley grouping lifts Sakar stability to rho=.86-.92 across 5 models.` *(83 chars)*
4. `Adebayo randomization exposes target-insensitive covariance in Oxford MLP (rho=.957).` *(85 chars)*
5. `Subject-disjoint baselines and 2,000-boot transfer CIs isolate shift and leakage.` *(81 chars)*

---

## 3. Structured Abstract (313 Words <= 350 — For *BMC MIDM* / *AI in Medicine*)

**Background:** Post-hoc explainable artificial intelligence (XAI) methods such as SHAP and LIME are routinely used to interpret machine learning models trained on Parkinson's disease (PD) voice cohorts, yet scoping reviews reveal that clinical studies depend predominantly on single-split visual bar charts without quantifying cross-fold stability, causal faithfulness, or label-randomization sensitivity. Building atop clean participant-disjoint baselines that eliminate speaker memorization and demographic confounding, we evaluate why post-hoc voice explanations fail under strong acoustic multicollinearity and high dimensionality.

**Methods:** On two SHA-256-verified UCI cohorts—Oxford PD (`195` recordings, `32` verified subject IDs, `22` features) and Sakar PD (`756` recordings, `252` subjects, `753` features plus `752`-feature acoustics-only gender ablation)—we enforce five-fold `StratifiedGroupKFold` validation across `10` baseline seeds and `K = 5` XAI audit seeds spanning `LogReg`, `RandomForest`, `HistGB`, calibrated `SVM_RBF`, and `MLP`. Cross-cohort transfer (`Oxford ↔ Sakar`) is quantified with `2,000` class-stratified subject bootstrap resamples and train-only out-of-fold Youden-$J$ calibration. XAI validity is tested using multi-seed fold rank correlation, SHAP–LIME Kendall $\tau$, bidirectional perturbation faithfulness (Deletion, Median-Mask Deletion, Insertion, and Grouped AOPC over random baselines), additive physiological-family Shapley grouping, and Adebayo label-randomization sanity controls adjusted via Holm–Bonferroni tests.

**Results:** Both cohorts exhibit severe multicollinearity (`24` Oxford pairs $|\rho| \ge .90$, VIF up to `1.51e7`; `4,441` Sakar pairs), causing raw SHAP instability across folds (`ρ = .284–.709` Oxford; `.402–.619` Sakar; Top-5 Sakar Jaccard `.044`). At `753` features, LIME fails causally ($\tau = .011–.026$; deletion AOPC `+.005–+.026`), whereas SHAP retains consistent positive excess across all perturbation curves. Physiological vocal-family summation stabilizes Sakar cross-fold SHAP rankings across all five architectures (`ρ = .857–.924`, $p_{\text{Holm}} \le 2.1 \times 10^{-5}$, Cohen's $d_z = 11.05–26.11$). Label randomization collapses core Sakar attributions (`<= 0` AOPC) yet leaves small-sample `Oxford MLP` saliency largely unchanged (`ρ = .957`, `+.098` trained vs. `+.100` randomized).

**Conclusions:** Trustworthy clinical speech XAI requires participant-disjoint validation paired with multi-seed stability checks, bidirectional perturbation faithfulness, physiological Shapley grouping, and randomization sanity controls.

---

## 4. Step-by-Step Submission Workflow (`Biomedical Signal Processing and Control` — Recommended #1)

### Step A — Create / Verify Your Author Profile
1. Create or log into an **Elsevier / Editorial Manager** account using **`wasimhezam@gmail.com`** (and link your **ORCID iD**—ORCID registration takes 2 minutes at `orcid.org` and prevents name disambiguation delays).
2. Confirm your affiliation displays identically across portal & Title Page: **Department of Computer Science, Taiz University, Taiz, Yemen**.

### Step B — Upload These Exact Ready Files in Editorial Manager

| Editorial Manager File Type | File to Upload from `docs/` | Verification Notes |
|---|---|---|
| **1. Cover Letter** | `docs/COVER_LETTER.docx` | Ready as-is for *Biomedical Signal Processing and Control* ($0 Subscription track selected). |
| **2. Title Page (with Author Details)** | `docs/TITLE_PAGE.docx` | Includes full title, running title, author, affiliation, word counts (`242` abstract / `4,425` body), CRediT, Ethics, Competing Interests (`none`), Funding, AI Disclosure, MIT repo URL. |
| **3. Highlights** | `docs/HIGHLIGHTS.docx` | Separate Word file with `5` bullets (`81–85` chars each). |
| **4. Manuscript (without Author Details)** | `docs/TECHNICAL_REPORT_BLINDED.docx` | scrubbed of author/institution/GitHub URLs + `docProps/{core,app}.xml` anonymized + **continuous margin line numbers enabled**! |
| **5. Figures (`fig1` to `fig6`)** | `docs/figures/vector/fig1_leakage_inflation.pdf` ... `fig6_faithfulness_sanity_and_gender.pdf` *(or `600`-DPI `.png`s in `docs/figures/`)* | Upload `fig1` through `fig6` in numeric order (`Figure 1` = collinearity heatmap `fig2`, `Figure 2` = leakage `fig1`, `Figure 3` = cross-dataset `fig5`, `Figure 4` = stability `fig3`, `Figure 5` = deletion curves `fig4`, `Figure 6` = sanity/gender `fig6`!). *Tip: Rename uploaded files `Figure_1_collinearity.pdf`, `Figure_2_leakage.pdf`, `Figure_3_transfer.pdf`, `Figure_4_stability.pdf`, `Figure_5_faithfulness.pdf`, `Figure_6_sanity_gender.pdf` if Editorial Manager asks for matched Figure 1..6 file names!* |
| **6. Declaration of Interest** | Statement in `TITLE_PAGE.docx` *(plus Elsevier CoI web form)* | Choose **"No competing interests to declare"** inside Elsevier's built-in Declaration Tool when prompted. |
| **7. Supplementary Material (Optional)** | Zipped clean codebase without `.git` & author identifiers, OR hold GitHub link until acceptance | For double-anonymized initial review, do **not** paste your personal GitHub URL into the blinded manuscript; share an anonymized code archive if uploading source files during review. |

> **Important Figure Number Mapping When Uploading:**  
> Inside the manuscript text, **Figure 1** embeds `fig2_collinearity_clusters`, **Figure 2** embeds `fig1_leakage_inflation`, **Figure 3** embeds `fig5_cross_dataset_shift`, **Figure 4** embeds `fig3_xai_stability_comparison`, **Figure 5** embeds `fig4_faithfulness_deletion_aopc`, and **Figure 6** embeds `fig6_faithfulness_sanity_and_gender`. When uploading individual figure files in Editorial Manager, match each upload caption to the **Figure 1–6 numbering inside the manuscript**!

### Step C — Metadata Fields Inside Editorial Manager
- **Article Type:** `Full Length Article` (Research Paper).
- **Title:** `Why Post-Hoc Explainable Artificial Intelligence Fails Under Acoustic Multicollinearity and High Dimensionality: Multi-Seed Faithfulness, LIME Collapse, and Grouped Shapley Remediation in Parkinson's Voice Diagnostics`
- **Abstract:** Copy-paste directly from [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) (`242` words; `< 250`-word cap compliant).
- **Keywords (`7` max usually — keep top 7 from your 9):** `Explainable AI; Parkinson's disease; SHAP; LIME; multicollinearity; causal faithfulness; data leakage` *(trim to 6–7 if portal caps keywords)*.
- **Publishing Option:** Choose **Subscription** (*no publication charge / $0 APC*).
- **Suggested Reviewers (`3–5` required by Elsevier):** Pick independent senior corresponding authors publishing recent `2023–2026` peer-reviewed papers on interpretable speech/PD diagnostics or feature collinearity/XAI faithfulness (with **zero** shared co-authorship or Taiz University affiliation), looking up their verified current university emails from their published journal articles.

### Step D — Pre-Click PDF Proof Check
Before clicking **Approve Submission**, download Editorial Manager's combined **"Submission PDF Proof"** and confirm:
1. Author name, Taiz University, and `github.com/wasimhezam` do **not** appear in the Manuscript section,
2. Continuous line numbers appear along the left margin,
3. All `6` figures match `Figure 1–6` order and text citations (`[1]–[39]`) render cleanly.

---

## 5. Alternate Ready-to-Use Cover Letters (If Submitting to Journal Option 2 or 3)

### Option 2 Cover Letter Swap — *Applied Soft Computing* (Elsevier)
Keep `docs/COVER_LETTER.md`, change the journal name from *Biomedical Signal Processing and Control* to ***Applied Soft Computing***, and insert this sentence right after `Oxford PD ...`:
> *Extending foundational time–frequency benchmark evaluations originally published in Applied Soft Computing (Sakar et al., 2019), our benchmark diagnoses how extreme predictor redundancy across wavelet and spectral descriptors destabilizes linear, ensemble, kernel, and neural post-hoc explanations unless repaired via physiological Shapley grouping.*

### Option 3 Cover Letter Swap — *BMC Medical Informatics and Decision Making* (Springer Nature)
1. Replace the unstructured abstract in the portal with the **`313`-word Structured Abstract** in **Section 3** above (`Background / Methods / Results / Conclusions`).
2. Upload `docs/TECHNICAL_REPORT.docx` (camera-ready copy, since *BMC MIDM* uses Transparent / single-anonymized review rather than double-blind).
3. Replace the closing paragraph of your Cover Letter with:
> *We confirm that this manuscript is original, has not been published previously, and is not under simultaneous consideration elsewhere. The study performs secondary analysis strictly on publicly archived de-identified UCI speech cohorts (`10.24432/C59C74`, `10.24432/C5MS4X`) with no competing financial or personal interests, and complies with TRIPOD+AI reporting standards. All benchmark code, SHA-256 checksums, statistical tables, and 14 automated CI checks are openly archived under the MIT License at github.com/wasimhezam/pd_xai_voice_diagnostics. Because the sole/corresponding author is affiliated with Taiz University in Yemen (a Research4Life Group A low-income country) and this research received no external grant funding, we respectfully request a full 100% Article Processing Charge (APC) waiver upon initial submission.*
