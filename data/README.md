# Dataset Documentation & SHA-256 Checksums

This directory archives the raw benchmark CSV tables from the **UCI Machine Learning Repository** (omitting redundant `.zip`/`.rar` bundles and the separate UPDRS telemonitoring subset) alongside harmonized `16`-descriptor cross-cohort extracts. SHA-256 integrity is verified automatically before every benchmark run and pytest check in [`src/data_preprocessing/datasets.py`](../src/data_preprocessing/datasets.py).

## 1. Oxford Parkinson's Disease Detection Dataset

- **Raw Table**: `raw/Oxford Parkinson's Disease Detection Dataset/parkinsons.data`
- **Metadata File**: `raw/Oxford Parkinson's Disease Detection Dataset/parkinsons.names`
- **UCI Repository DOI**: [`10.24432/C59C74`](https://doi.org/10.24432/C59C74) *(CC BY 4.0; Little, 2007)*
- **Primary Paper**: Little et al. (2009), *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. DOI: [`10.1109/TBME.2008.2005954`](https://doi.org/10.1109/TBME.2008.2005954)
- **Observed Schema**: `195` sustained-vowel recordings × `24` columns (`name`, `22` acoustic predictors, binary `status`), `0` missing entries.
- **Subject-Identifier Verification**: Although `parkinsons.names` states 31 speakers (23 PD, 8 controls), parsing the `phon_R01_Sxx` token in `name` yields **`32` distinct subject IDs** (`24` PD = 147 recordings; `8` healthy controls = 48 recordings; 6–7 recordings per participant), matching Twala (2026).
- **SHA-256**: `a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5`

## 2. Parkinson's Disease Classification Dataset (Sakar et al.)

- **Raw Table**: `raw/Parkinson's Disease Classification Dataset/pd_speech_features.csv`
- **UCI Repository DOI**: [`10.24432/C5MS4X`](https://doi.org/10.24432/C5MS4X) *(Sakar et al., 2018)*
- **Primary Paper**: Sakar et al. (2019), *Applied Soft Computing*, 74, 255–263. DOI: [`10.1016/j.asoc.2018.10.022`](https://doi.org/10.1016/j.asoc.2018.10.022)
- **Observed Schema**: `756` recordings × `755` columns (`id`, `753` predictors comprising binary `gender` + `752` pure acoustic descriptors covering baseline perturbation, intensity, formants, bandwidth, vocal fold, MFCC, DWT, and TQWT features, binary `class`), `0` missing entries. Excluding `gender` (`drop_gender=True`) runs the `752`-feature acoustics-only ablation.
- **Subject-Identifier Verification**: **`252` distinct subject `id`s** (`188` PD = 564 recordings; `64` healthy controls = 192 recordings; 3 phonations per participant).
- **SHA-256**: `9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab`

## 3. Harmonized Cross-Dataset Feature Set (16 Shared Descriptors)

Both corpora share `16` clinical acoustic predictors aligned into `data/processed/shared_16_features_metadata.csv`:
- **Frequency perturbation (Jitter)**: `Jitter_pct`, `Jitter_abs`, `Jitter_RAP`, `Jitter_PPQ`, `Jitter_DDP`
- **Amplitude perturbation (Shimmer)**: `Shimmer`, `Shimmer_dB`, `Shimmer_APQ3`, `Shimmer_APQ5`, `Shimmer_APQ11`, `Shimmer_DDA`
- **Harmonicity / Noise**: `NHR`, `HNR`
- **Nonlinear Complexity**: `RPDE`, `DFA`, `PPE` *(Note: `PPE` exhibits extreme distributional divergence between Oxford [median `0.194`] and Sakar [median `0.810`], $\text{SMD} = +3.97$, explicitly evaluated in the external transfer experiments.)*
