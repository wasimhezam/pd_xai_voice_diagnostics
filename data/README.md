# Datasets Documentation & Checksums

This repository includes the two clean CSV benchmark files from the **UCI Machine Learning Repository** (omitting redundant `.zip`/`.rar` archives and the separate UPDRS telemonitoring subset via `.gitignore`).

## 1. Oxford Parkinson's Disease Detection Dataset
- **File**: `raw/Oxford Parkinson's Disease Detection Dataset/parkinsons.data`
- **Metadata**: `raw/Oxford Parkinson's Disease Detection Dataset/parkinsons.names`
- **Verified DOI**: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74)
- **License**: CC BY 4.0 (Little et al., 2007/2008)
- **Observed Schema**: `195` recordings × `24` columns (`name`, `22` acoustic predictors, binary `status`), `0` missing values.
- **Subject Grouping Verification**:
  - `parkinsons.names` describes 31 individuals (23 PD, 8 healthy controls).
  - Parsing the `phon_R01_Sxx` participant identifier in `parkinsons.data` yields **`32` distinct subject IDs** (`24` PD = 147 recordings; `8` healthy = 48 recordings; 6–7 recordings per participant).
- **SHA-256**: `a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5`

## 2. Parkinson's Disease Classification Dataset (Sakar et al.)
- **File**: `raw/Parkinson's Disease Classification Dataset/pd_speech_features.csv`
- **Verified DOI**: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) *(corrected from misprinted `C51G8N` in earlier proposal notes)*
- **Citation**: Sakar et al. (2019), *Applied Soft Computing* / UCI Repository
- **Observed Schema**: `756` recordings × `755` columns (`id`, `753` predictors covering `gender` + baseline, intensity, formant, bandwidth, vocal fold, MFCC, wavelet, and TQWT features, binary `class`), `0` missing values.
- **Subject Grouping Verification**:
  - **`252` distinct subject `id`s** (`188` PD = 564 recordings; `64` healthy = 192 recordings; 3 recordings per participant).
- **SHA-256**: `9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab`

## 3. Harmonized Cross-Dataset Feature Set (16 Shared Descriptors)
Both datasets share 16 standard acoustic measures mapped into `data/processed/shared_16_features_metadata.csv`:
- **Frequency perturbation (Jitter)**: `Jitter_pct`, `Jitter_abs`, `Jitter_RAP`, `Jitter_PPQ`, `Jitter_DDP`
- **Amplitude perturbation (Shimmer)**: `Shimmer`, `Shimmer_dB`, `Shimmer_APQ3`, `Shimmer_APQ5`, `Shimmer_APQ11`, `Shimmer_DDA`
- **Noise / Harmonicity**: `NHR`, `HNR`
- **Nonlinear Complexity**: `RPDE`, `DFA`, `PPE` *(Note: `PPE` exhibits a major distributional shift/sign discrepancy between Oxford [median 0.194] and Sakar [median 0.810], which is explicitly audited in the cross-dataset experiments.)*
