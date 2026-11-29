"""Single CLI entry point running the complete PD Voice XAI benchmark pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data_preprocessing.collinearity import (
    cluster_collinear_features,
    compute_spearman_summary,
)
from src.data_preprocessing.datasets import (
    harmonize_shared_features,
    load_oxford,
    load_sakar,
    verify_dataset_checksums,
)
from src.models.benchmark import (
    run_cross_dataset_transfer,
    run_within_dataset_benchmark,
)
from src.utils.plotting import (
    plot_collinearity_heatmap,
    plot_cross_dataset_shift,
    plot_faithfulness_deletion,
    plot_leakage_inflation,
    plot_xai_stability_comparison,
)
from src.xai_analysis.stability_faithfulness import run_xai_audit_for_dataset


def run_all(repo_root: Path, config_path: Path) -> dict[str, Any]:
    """Execute Phases 1-4 sequentially and persist curated tables, JSONs, and figures."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    n_splits = int(cfg["cv"]["n_splits"])
    threshold = float(cfg["cv"]["classification_threshold"])
    rho_thr = float(cfg["collinearity"]["spearman_alert_threshold"])
    cluster_dist = float(cfg["collinearity"]["cluster_distance_threshold"])
    xai_cfg = cfg["xai"]

    checksums = verify_dataset_checksums(repo_root)
    if not all(checksums.values()):
        raise RuntimeError(f"Dataset checksum mismatch detected: {checksums}")

    ox = load_oxford(repo_root)
    sk = load_sakar(repo_root)
    ox16, sk16, shared_meta = harmonize_shared_features(repo_root)

    # Save curated harmonized datasets & metadata under data/processed/
    proc_dir = repo_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    shared_meta.to_csv(proc_dir / "shared_16_features_metadata.csv", index=False)

    ox16_df = ox16.X.copy()
    ox16_df.insert(0, "subject_id", ox16.groups)
    ox16_df["status"] = ox16.y
    ox16_df.to_csv(proc_dir / "oxford_shared_16.csv", index=False)

    sk16_df = sk16.X.copy()
    sk16_df.insert(0, "subject_id", sk16.groups)
    sk16_df["status"] = sk16.y
    sk16_df.to_csv(proc_dir / "sakar_shared_16.csv", index=False)

    # Phase 1 collinearity & clustering diagnostics
    col_ox = compute_spearman_summary(ox, threshold=rho_thr, compute_vif=True)
    col_sk = compute_spearman_summary(sk, threshold=rho_thr, compute_vif=False)
    clusters_ox = cluster_collinear_features(ox, distance_threshold=cluster_dist)
    clusters_sk = cluster_collinear_features(sk, distance_threshold=cluster_dist)

    # Phase 2 predictive leakage & cross-dataset transfer benchmark
    bench_ox = run_within_dataset_benchmark(ox, seeds=seeds, n_splits=n_splits, threshold=threshold)
    bench_sk = run_within_dataset_benchmark(sk, seeds=seeds, n_splits=n_splits, threshold=threshold)
    transfer = run_cross_dataset_transfer(ox16, sk16, seed=seeds[0], threshold=threshold)

    # Phase 3 quantitative XAI stability, leakage shift, agreement & faithfulness
    xai_ox = run_xai_audit_for_dataset(
        ox,
        model_names=["LogReg", "RandomForest", "HistGB", "SVM_RBF", "MLP"],
        n_splits=n_splits,
        seed=seeds[0],
        cluster_distance_threshold=cluster_dist,
        faithfulness_max_steps=int(xai_cfg["faithfulness_max_steps"]),
        lime_num_samples=int(xai_cfg["lime_num_samples"]),
        run_lime=True,
    )
    # On 753-feature Sakar, evaluate fast exact Tree/Linear explainers + LIME on LogReg/RandomForest/HistGB
    xai_sk = run_xai_audit_for_dataset(
        sk,
        model_names=["LogReg", "RandomForest", "HistGB"],
        n_splits=n_splits,
        seed=seeds[0],
        cluster_distance_threshold=cluster_dist,
        faithfulness_max_steps=int(xai_cfg["faithfulness_max_steps"]),
        lime_num_samples=300,
        run_lime=True,
        max_lime_eval_per_fold=25,
    )

    # Persist machine-readable reports
    rep_dir = repo_root / "results" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    full_report = {
        "config": cfg,
        "checksums": checksums,
        "collinearity": {
            "Oxford_PD": col_ox,
            "Sakar_PD": col_sk,
            "Oxford_clusters_count": len(clusters_ox),
            "Sakar_clusters_count": len(clusters_sk),
        },
        "benchmark": {
            "Oxford_PD": bench_ox,
            "Sakar_PD": bench_sk,
            "cross_dataset_transfer": transfer,
        },
        "xai_audit": {
            "Oxford_PD": xai_ox,
            "Sakar_PD": xai_sk,
        },
    }
    (rep_dir / "full_benchmark_report.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )

    pd.DataFrame(bench_ox["summary"]).to_csv(rep_dir / "oxford_within_summary.csv", index=False)
    pd.DataFrame(bench_sk["summary"]).to_csv(rep_dir / "sakar_within_summary.csv", index=False)
    pd.DataFrame(transfer).to_csv(rep_dir / "cross_dataset_transfer.csv", index=False)

    # Also store lightweight curated summary CSVs inside docs/data_summary/ for GitHub visibility
    docs_data = repo_root / "docs" / "tables"
    docs_data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bench_ox["summary"]).to_csv(docs_data / "oxford_within_summary.csv", index=False)
    pd.DataFrame(bench_sk["summary"]).to_csv(docs_data / "sakar_within_summary.csv", index=False)
    pd.DataFrame(transfer).to_csv(docs_data / "cross_dataset_transfer.csv", index=False)

    # Phase 4 figures into docs/figures/ (committed for GitHub rendering)
    fig_dir = repo_root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_leakage_inflation(
        bench_ox["summary"], bench_sk["summary"], fig_dir / "fig1_leakage_inflation.png"
    )
    plot_collinearity_heatmap(ox, fig_dir / "fig2_collinearity_clusters.png")
    plot_xai_stability_comparison(
        xai_ox, xai_sk, fig_dir / "fig3_xai_stability_comparison.png"
    )
    plot_faithfulness_deletion(
        xai_ox, xai_sk, fig_dir / "fig4_faithfulness_deletion_aopc.png"
    )
    plot_cross_dataset_shift(
        transfer, shared_meta, ox16, sk16, fig_dir / "fig5_cross_dataset_shift.png"
    )

    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    cfg_path = args.config or (args.repo_root / "config" / "benchmark.yaml")
    report = run_all(args.repo_root, cfg_path)
    print(
        f"Benchmark finished. Oxford clusters={report['collinearity']['Oxford_clusters_count']}, "
        f"Sakar clusters={report['collinearity']['Sakar_clusters_count']}."
    )


if __name__ == "__main__":
    main()
