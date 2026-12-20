"""Dataset loaders, checksum verification, and cross-dataset harmonization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_SHA256: dict[str, str] = {
    "oxford": "a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5",
    "sakar": "9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab",
}

SHARED_16_MAP: list[tuple[str, str, str]] = [
    ("Jitter_pct", "MDVP:Jitter(%)", "locPctJitter"),
    ("Jitter_abs", "MDVP:Jitter(Abs)", "locAbsJitter"),
    ("Jitter_RAP", "MDVP:RAP", "rapJitter"),
    ("Jitter_PPQ", "MDVP:PPQ", "ppq5Jitter"),
    ("Jitter_DDP", "Jitter:DDP", "ddpJitter"),
    ("Shimmer", "MDVP:Shimmer", "locShimmer"),
    ("Shimmer_dB", "MDVP:Shimmer(dB)", "locDbShimmer"),
    ("Shimmer_APQ3", "Shimmer:APQ3", "apq3Shimmer"),
    ("Shimmer_APQ5", "Shimmer:APQ5", "apq5Shimmer"),
    ("Shimmer_APQ11", "MDVP:APQ", "apq11Shimmer"),
    ("Shimmer_DDA", "Shimmer:DDA", "ddaShimmer"),
    ("NHR", "NHR", "meanNoiseToHarmHarmonicity"),
    ("HNR", "HNR", "meanHarmToNoiseHarmonicity"),
    ("RPDE", "RPDE", "RPDE"),
    ("DFA", "DFA", "DFA"),
    ("PPE", "PPE", "PPE"),
]

OXFORD_FAMILIES: dict[str, str] = {
    "MDVP:Fo(Hz)": "Fundamental_Freq",
    "MDVP:Fhi(Hz)": "Fundamental_Freq",
    "MDVP:Flo(Hz)": "Fundamental_Freq",
    "MDVP:Jitter(%)": "Jitter_Perturbation",
    "MDVP:Jitter(Abs)": "Jitter_Perturbation",
    "MDVP:RAP": "Jitter_Perturbation",
    "MDVP:PPQ": "Jitter_Perturbation",
    "Jitter:DDP": "Jitter_Perturbation",
    "MDVP:Shimmer": "Shimmer_Perturbation",
    "MDVP:Shimmer(dB)": "Shimmer_Perturbation",
    "Shimmer:APQ3": "Shimmer_Perturbation",
    "Shimmer:APQ5": "Shimmer_Perturbation",
    "MDVP:APQ": "Shimmer_Perturbation",
    "Shimmer:DDA": "Shimmer_Perturbation",
    "NHR": "Harmonicity_Noise",
    "HNR": "Harmonicity_Noise",
    "RPDE": "Nonlinear_Complexity",
    "DFA": "Nonlinear_Complexity",
    "spread1": "Nonlinear_F0_Spread",
    "spread2": "Nonlinear_F0_Spread",
    "D2": "Nonlinear_Complexity",
    "PPE": "Nonlinear_F0_Spread",
}


@dataclass(frozen=True)
class DatasetBundle:
    """Immutable container holding features, labels, and subject identifiers."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    source_path: Path


def oxford_path(repo_root: Path) -> Path:
    """Return canonical path to the Oxford PD CSV."""
    return (
        repo_root
        / "data/raw/Oxford Parkinson's Disease Detection Dataset/parkinsons.data"
    )


def sakar_path(repo_root: Path) -> Path:
    """Return canonical path to the Sakar PD CSV."""
    return (
        repo_root
        / "data/raw/Parkinson's Disease Classification Dataset/pd_speech_features.csv"
    )


def verify_dataset_checksums(repo_root: Path) -> dict[str, bool]:
    """Verify SHA-256 digests of both raw benchmark CSV files."""
    paths = {"oxford": oxford_path(repo_root), "sakar": sakar_path(repo_root)}
    results: dict[str, bool] = {}
    for key, path in paths.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        results[key] = digest == EXPECTED_SHA256[key]
    return results


def load_oxford(repo_root: Path) -> DatasetBundle:
    """Load Oxford PD dataset with participant IDs parsed from recording names."""
    path = oxford_path(repo_root)
    df = pd.read_csv(path)
    groups = df["name"].str.rsplit("_", n=1).str[0].to_numpy()
    y = df["status"].to_numpy(dtype=int)
    X = df.drop(columns=["name", "status"]).astype(float)
    return DatasetBundle(
        name="Oxford_PD",
        X=X,
        y=y,
        groups=groups,
        feature_names=list(X.columns),
        source_path=path,
    )


def load_sakar(repo_root: Path, drop_gender: bool = False) -> DatasetBundle:
    """Load Sakar PD Classification dataset, optionally excluding gender covariate."""
    path = sakar_path(repo_root)
    df = pd.read_csv(path, header=1)
    groups = df["id"].to_numpy()
    y = df["class"].to_numpy(dtype=int)
    drop_cols = ["id", "class"] + (["gender"] if drop_gender else [])
    X = df.drop(columns=drop_cols).astype(float)
    name = "Sakar_PD_AcousticsOnly" if drop_gender else "Sakar_PD"
    return DatasetBundle(
        name=name,
        X=X,
        y=y,
        groups=groups,
        feature_names=list(X.columns),
        source_path=path,
    )


def assign_sakar_family(feature_name: str) -> str:
    """Map a Sakar 753-feature column name to its physiological acoustic family."""
    low = feature_name.lower()
    if feature_name == "gender":
        return "Demographics"
    if "jitter" in low:
        return "Jitter_Perturbation"
    if "shimmer" in low:
        return "Shimmer_Perturbation"
    if "harmonicity" in low or "gne" in low or "vfer" in low or "imf" in low:
        return "Harmonicity_Noise_VocalFold"
    if feature_name in {"PPE", "DFA", "RPDE"} or "pulse" in low or "period" in low:
        return "Nonlinear_F0_Pulse"
    if "intensity" in low or feature_name in {"f1", "f2", "f3", "f4", "b1", "b2", "b3", "b4"} or low.startswith("gq_"):
        return "Intensity_Formant_Glottal"
    if "mfcc" in low or "log_energy" in low or "delta" in low:
        return "MFCC_Spectral"
    if "tqwt" in low:
        return "TQWT_Wavelet"
    return "DWT_Wavelet"


def harmonize_shared_features(
    repo_root: Path,
) -> tuple[DatasetBundle, DatasetBundle, pd.DataFrame]:
    """Align Oxford and Sakar onto their 16 shared acoustic descriptors."""
    ox = load_oxford(repo_root)
    sk = load_sakar(repo_root)

    canon_names = [item[0] for item in SHARED_16_MAP]
    ox_cols = [item[1] for item in SHARED_16_MAP]
    sk_cols = [item[2] for item in SHARED_16_MAP]

    X_ox = ox.X[ox_cols].copy()
    X_ox.columns = canon_names
    X_sk = sk.X[sk_cols].copy()
    X_sk.columns = canon_names

    meta_rows = []
    for canon, ox_col, sk_col in SHARED_16_MAP:
        meta_rows.append({
            "canonical_name": canon,
            "oxford_column": ox_col,
            "sakar_column": sk_col,
            "family": OXFORD_FAMILIES[ox_col],
            "oxford_median": float(ox.X[ox_col].median()),
            "sakar_median": float(sk.X[sk_col].median()),
            "oxford_iqr": float(ox.X[ox_col].quantile(0.75) - ox.X[ox_col].quantile(0.25)),
            "sakar_iqr": float(sk.X[sk_col].quantile(0.75) - sk.X[sk_col].quantile(0.25)),
        })

    ox_shared = DatasetBundle(
        name="Oxford_PD_16",
        X=X_ox,
        y=ox.y,
        groups=ox.groups,
        feature_names=canon_names,
        source_path=ox.source_path,
    )
    sk_shared = DatasetBundle(
        name="Sakar_PD_16",
        X=X_sk,
        y=sk.y,
        groups=sk.groups,
        feature_names=canon_names,
        source_path=sk.source_path,
    )
    return ox_shared, sk_shared, pd.DataFrame(meta_rows)
