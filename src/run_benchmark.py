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
    plot_faithfulness_sanity_and_gender,
    plot_leakage_inflation,
    plot_xai_stability_comparison,
)
from src.xai_analysis.stability_faithfulness import run_multi_seed_xai_audit


def _flatten_xai_table(
    ox_xai: dict[str, Any], sk_xai: dict[str, Any]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for ds_label, report in [("Oxford_PD", ox_xai), ("Sakar_PD", sk_xai)]:
        for model_name, entry in report["models"].items():
            ms = entry.get("multi_seed_summary", {})
            sg = entry["stability_and_grouping"]
            lk = entry["leakage_distortion_naive_vs_clean"]
            agr = entry.get("shap_vs_lime_agreement", {})
            san = entry.get("randomization_sanity", {})
            rows.append({
                "dataset": ds_label,
                "model": model_name,
                "n_xai_seeds": ms.get("n_seeds", 1),
                "raw_rho_mean": ms.get("raw_rho_mean", sg["raw_features"]["mean_spearman_rho"]),
                "raw_rho_sd": ms.get("raw_rho_sd", 0.0),
                "raw_top5_jaccard": ms.get("raw_top5_jaccard_mean", sg["raw_features"]["top5_jaccard_mean"]),
                "cluster_rho_mean": ms.get("cluster_rho_mean", sg["correlation_clusters"]["mean_spearman_rho"]),
                "cluster_rho_sd": ms.get("cluster_rho_sd", 0.0),
                "family_rho_mean": ms.get("family_rho_mean", sg["physiological_families"]["mean_spearman_rho"]),
                "family_rho_sd": ms.get("family_rho_sd", 0.0),
                "family_top3_jaccard": ms.get("family_top3_jaccard_mean", sg["physiological_families"]["top3_jaccard_mean"]),
                "shap_del_aopc_mean": ms.get("shap_del_aopc_mean", entry["shap_faithfulness"]["mean_aopc_excess"]),
                "shap_del_aopc_sd": ms.get("shap_del_aopc_sd", 0.0),
                "shap_median_del_aopc": ms.get("shap_median_del_aopc_mean", entry["shap_faithfulness"]["mean_median_mask_aopc_excess"]),
                "shap_ins_aopc_mean": ms.get("shap_ins_aopc_mean", entry["shap_faithfulness"]["mean_insertion_aopc_excess"]),
                "shap_ins_aopc_sd": ms.get("shap_ins_aopc_sd", 0.0),
                "group_del_aopc_mean": ms.get("group_del_aopc_mean", entry["shap_faithfulness"]["mean_group_deletion_aopc_excess"]),
                "group_del_aopc_sd": ms.get("group_del_aopc_sd", 0.0),
                "lime_del_aopc_mean": ms.get("lime_del_aopc_mean", entry.get("lime_faithfulness", {}).get("mean_aopc_excess")),
                "lime_ins_aopc_mean": ms.get("lime_ins_aopc_mean", entry.get("lime_faithfulness", {}).get("mean_insertion_aopc_excess")),
                "shap_lime_tau_mean": ms.get("shap_lime_tau_mean", agr.get("kendall_tau_mean")),
                "shap_lime_top5_overlap": ms.get("shap_lime_top5_overlap_mean", agr.get("top5_overlap_mean")),
                "leakage_shap_rho": lk["global_spearman_rho"],
                "leakage_top5_jaccard": lk["top5_jaccard"],
                "sanity_trained_aopc": san.get("trained_aopc_excess"),
                "sanity_random_shap_on_trained_aopc": san.get("randomized_shap_on_trained_aopc_excess"),
                "sanity_rank_rho": san.get("importance_spearman_trained_vs_random"),
            })
    return pd.DataFrame(rows)


def _run_or_load_cache(cache_path: Path, use_cache: bool, fn: Any) -> Any:
    if use_cache and cache_path.exists():
        print(f"  [Cache] Loaded {cache_path.name}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))
    res = fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(res), encoding="utf-8")
    return res


def run_all(repo_root: Path, config_path: Path, use_cache: bool = True) -> dict[str, Any]:
    """Execute Phases 1-4 sequentially and persist curated tables, JSONs, and figures."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    xai_seeds: list[int] = [int(s) for s in cfg.get("xai_seeds", seeds[:5])]
    n_splits = int(cfg["cv"]["n_splits"])
    threshold = float(cfg["cv"]["classification_threshold"])
    rho_thr = float(cfg["collinearity"]["spearman_alert_threshold"])
    cluster_dist = float(cfg["collinearity"]["cluster_distance_threshold"])
    xai_cfg = cfg["xai"]
    cache_dir = repo_root / "results" / "reports" / ".cache"

    checksums = verify_dataset_checksums(repo_root)
    if not all(checksums.values()):
        raise RuntimeError(f"Dataset checksum mismatch detected: {checksums}")

    ox = load_oxford(repo_root)
    sk = load_sakar(repo_root, drop_gender=False)
    sk_no_gender = load_sakar(repo_root, drop_gender=True)
    ox16, sk16, shared_meta = harmonize_shared_features(repo_root)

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

    # Phase 1: Collinearity & clustering diagnostics
    col_ox = compute_spearman_summary(ox, threshold=rho_thr, compute_vif=True)
    col_sk = compute_spearman_summary(sk, threshold=rho_thr, compute_vif=False)
    clusters_ox = cluster_collinear_features(ox, distance_threshold=cluster_dist)
    clusters_sk = cluster_collinear_features(sk, distance_threshold=cluster_dist)

    # Phase 2: Within-dataset leakage benchmark + Sakar gender ablation + cross-dataset transfer
    print("[Phase 2a] Running 10-seed Oxford benchmark...", flush=True)
    bench_ox = _run_or_load_cache(
        cache_dir / "phase2a_ox.json",
        use_cache,
        lambda: run_within_dataset_benchmark(ox, seeds=seeds, n_splits=n_splits, threshold=threshold),
    )
    print("[Phase 2b] Running 10-seed Sakar benchmark...", flush=True)
    bench_sk = _run_or_load_cache(
        cache_dir / "phase2b_sk.json",
        use_cache,
        lambda: run_within_dataset_benchmark(sk, seeds=seeds, n_splits=n_splits, threshold=threshold),
    )
    print("[Phase 2c] Running 10-seed Sakar acoustics-only ablation (subject_wise)...", flush=True)
    bench_sk_nogender = _run_or_load_cache(
        cache_dir / "phase2c_sk_nogender.json",
        use_cache,
        lambda: run_within_dataset_benchmark(
            sk_no_gender, seeds=seeds, n_splits=n_splits, threshold=threshold, regimes=("subject_wise",)
        ),
    )
    n_boot = int(cfg["cv"].get("transfer_bootstrap_resamples", 2000))
    print(f"[Phase 2d] Running cross-dataset transfer + Youden threshold + {n_boot}-boot CIs...", flush=True)
    transfer = _run_or_load_cache(
        cache_dir / "phase2d_transfer.json",
        use_cache,
        lambda: run_cross_dataset_transfer(
            ox16, sk16, seed=seeds[0], threshold=threshold, n_boot=n_boot
        ),
    )
    print("[Phase 2] Complete.", flush=True)

    gender_rows: list[dict[str, Any]] = []
    for label, s_list in [
        ("With Gender (753f)", bench_sk["summary"]),
        ("Acoustics Only (752f)", bench_sk_nogender["summary"]),
    ]:
        for row in s_list:
            if row["regime"] == "subject_wise":
                gender_rows.append({
                    "feature_set": label,
                    "model": row["model"],
                    "subj_balanced_accuracy_mean": row["subj_balanced_accuracy_mean"],
                    "subj_balanced_accuracy_sd": row["subj_balanced_accuracy_sd"],
                    "subj_roc_auc_mean": row["subj_roc_auc_mean"],
                    "subj_roc_auc_sd": row["subj_roc_auc_sd"],
                    "subj_ece_mean": row["subj_ece_mean"],
                })
    gender_df = pd.DataFrame(gender_rows)

    # Phase 3: Multi-seed quantitative XAI stability, Insertion/Group AOPC & sanity check
    print(f"[Phase 3] Running K={len(xai_seeds)} XAI audit on Oxford_PD...", flush=True)
    all_5_models = ["LogReg", "RandomForest", "HistGB", "SVM_RBF", "MLP"]
    xai_ox = _run_or_load_cache(
        cache_dir / "phase3a_xai_ox.json",
        use_cache,
        lambda: run_multi_seed_xai_audit(
            ox,
            model_names=all_5_models,
            seeds=xai_seeds,
            n_splits=n_splits,
            cluster_distance_threshold=cluster_dist,
            faithfulness_max_steps=int(xai_cfg["faithfulness_max_steps"]),
            lime_num_samples=int(xai_cfg["lime_num_samples"]),
            background_size=int(xai_cfg["shap_background_size"]),
        ),
    )
    print(f"[Phase 3] Running K={len(xai_seeds)} XAI audit on Sakar_PD...", flush=True)
    xai_sk = _run_or_load_cache(
        cache_dir / "phase3b_xai_sk.json",
        use_cache,
        lambda: run_multi_seed_xai_audit(
            sk,
            model_names=all_5_models,
            seeds=xai_seeds,
            n_splits=n_splits,
            cluster_distance_threshold=cluster_dist,
            faithfulness_max_steps=int(xai_cfg["faithfulness_max_steps"]),
            lime_num_samples=250,
            max_lime_eval_per_fold=15,
            background_size=25,
        ),
    )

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
            "Sakar_PD_gender_ablation": gender_rows,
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

    xai_df = _flatten_xai_table(xai_ox, xai_sk)
    xai_paired_df = pd.DataFrame(xai_ox["paired_tests"] + xai_sk["paired_tests"])

    # Persist lightweight summary CSVs and JSON inside docs/tables/ so notebook runs cleanly off-repo!
    for out_dir in (rep_dir, repo_root / "docs" / "tables"):
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(bench_ox["summary"]).to_csv(out_dir / "oxford_within_summary.csv", index=False)
        pd.DataFrame(bench_sk["summary"]).to_csv(out_dir / "sakar_within_summary.csv", index=False)
        pd.DataFrame(transfer).to_csv(out_dir / "cross_dataset_transfer.csv", index=False)
        xai_df.to_csv(out_dir / "xai_audit_summary.csv", index=False)
        xai_paired_df.to_csv(out_dir / "xai_paired_tests.csv", index=False)
        gender_df.to_csv(out_dir / "sakar_gender_ablation.csv", index=False)

    summary_json = {
        "checksums": checksums,
        "collinearity": {
            "Oxford_clusters_count": len(clusters_ox),
            "Sakar_clusters_count": len(clusters_sk),
            "Oxford_pairs_ge_threshold": col_ox["n_pairs_ge_threshold"],
            "Oxford_vif_gt_10": col_ox.get("n_features_vif_gt_10"),
            "Sakar_pairs_ge_threshold": col_sk["n_pairs_ge_threshold"],
        },
        "paired_tests_within": {
            "Oxford_PD": bench_ox["paired_tests"],
            "Sakar_PD": bench_sk["paired_tests"],
            "Oxford_PD_subject": bench_ox["paired_tests_subject"],
            "Sakar_PD_subject": bench_sk["paired_tests_subject"],
        },
        "xai_paired_tests": xai_ox["paired_tests"] + xai_sk["paired_tests"],
    }
    (repo_root / "docs" / "tables" / "benchmark_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    # Phase 4: Generate all 6 publication figures in docs/figures/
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
    plot_faithfulness_sanity_and_gender(
        xai_ox, xai_sk, gender_df, fig_dir / "fig6_faithfulness_sanity_and_gender.png"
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
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute all phases ignoring cached JSON checkpoints.",
    )
    args = parser.parse_args()
    cfg_path = args.config or (args.repo_root / "config" / "benchmark.yaml")
    report = run_all(args.repo_root, cfg_path, use_cache=not args.no_cache)
    print(
        f"Benchmark finished. Oxford clusters={report['collinearity']['Oxford_clusters_count']}, "
        f"Sakar clusters={report['collinearity']['Sakar_clusters_count']}."
    )


if __name__ == "__main__":
    main()
