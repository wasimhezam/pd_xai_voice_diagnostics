"""Publication-grade visualization suite for the PD Voice XAI benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing.datasets import DatasetBundle


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save_figure(
    fig_or_grid: Any,
    out_path: Path,
    vector_formats: tuple[str, ...] = ("pdf", "svg"),
) -> None:
    """Persist 600-DPI raster output alongside editable vector copies in vector/."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_or_grid.savefig(out_path)
    vec_dir = out_path.parent / "vector"
    vec_dir.mkdir(parents=True, exist_ok=True)
    for fmt in vector_formats:
        fig_or_grid.savefig(vec_dir / f"{out_path.stem}.{fmt}")
    fig = fig_or_grid.fig if hasattr(fig_or_grid, "fig") else fig_or_grid
    plt.close(fig)


def plot_leakage_inflation(
    ox_summary: list[dict[str, Any]],
    sk_summary: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot Balanced Accuracy and ROC-AUC across validation regimes for both datasets."""
    _set_style()
    regime_order = [
        ("naive_presplit_smote", "Pre-Split SMOTE\n(Double Leakage)"),
        ("naive_row", "Naive Row CV\n(Speaker Leakage)"),
        ("subject_wise", "Subject-Wise CV\n(Clean Baseline)"),
        ("subject_wise_smote", "Subject-Wise\n+ In-Fold SMOTE"),
        ("subject_wise_weighted", "Subject-Wise\n+ Class Weight"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    datasets = [("Oxford_PD (32 subjects, 195 rec.)", ox_summary), ("Sakar_PD (252 subjects, 756 rec.)", sk_summary)]
    metrics = [("balanced_accuracy_mean", "balanced_accuracy_sd", "Balanced Accuracy"), ("roc_auc_mean", "roc_auc_sd", "ROC-AUC")]

    palette = sns.color_palette("Set2", n_colors=5)
    for col_idx, (ds_title, summary) in enumerate(datasets):
        df = pd.DataFrame(summary)
        for row_idx, (m_col, sd_col, m_label) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            models = df["model"].unique().tolist()
            x = np.arange(len(regime_order))
            width = 0.15
            for m_i, model in enumerate(models):
                sub = df[df["model"] == model].set_index("regime")
                vals = [float(sub.loc[r, m_col]) for r, _ in regime_order]
                errs = [float(sub.loc[r, sd_col]) for r, _ in regime_order]
                offset = (m_i - (len(models) - 1) / 2.0) * width
                ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    yerr=errs,
                    capsize=2,
                    label=model if (row_idx == 0 and col_idx == 0) else None,
                    color=palette[m_i],
                    edgecolor="white",
                    linewidth=0.6,
                )
            ax.set_ylim(0.50, 1.03)
            ax.set_ylabel(m_label)
            if row_idx == 0:
                ax.set_title(ds_title, fontweight="bold")
            if row_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels([lbl for _, lbl in regime_order], fontsize=8.5)
            ax.axhline(0.90, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        "Validation Regime Impact: Leakage-Driven Inflation vs. Subject-Disjoint Generalization (10 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    _save_figure(fig, out_path)


def plot_collinearity_heatmap(bundle: DatasetBundle, out_path: Path) -> None:
    """Plot hierarchical-clustered absolute Spearman correlation heatmap on Oxford features."""
    _set_style()
    corr = bundle.X.corr(method="spearman").abs()
    g = sns.clustermap(
        corr,
        cmap="mako",
        vmin=0.0,
        vmax=1.0,
        figsize=(10.5, 9.5),
        linewidths=0.3,
        cbar_kws={"label": "|Spearman rho|"},
    )
    g.fig.suptitle(
        "Oxford PD Acoustic Feature Redundancy (|Spearman rho| Clustering; 14/22 VIF > 10)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    _save_figure(g, out_path)


def plot_xai_stability_comparison(
    ox_xai: dict[str, Any],
    sk_xai: dict[str, Any],
    out_path: Path,
) -> None:
    """Compare multi-seed raw vs. cluster vs. physiological-family SHAP fold stability."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    palette = ["#3b528b", "#21918c", "#5ec962"]
    grans = [
        ("Raw Features", "raw_rho_mean", "raw_rho_sd", "raw_features"),
        ("Corr. Clusters", "cluster_rho_mean", "cluster_rho_sd", "correlation_clusters"),
        ("Acoustic Families", "family_rho_mean", "family_rho_sd", "physiological_families"),
    ]
    for idx, (ax, (ds_label, report)) in enumerate(
        zip(axes, [("Oxford_PD", ox_xai), ("Sakar_PD", sk_xai)])
    ):
        models = list(report["models"].keys())
        x = np.arange(len(models))
        width = 0.25
        for g_i, (g_name, m_key, s_key, fallback_key) in enumerate(grans):
            vals, errs = [], []
            for model in models:
                entry = report["models"][model]
                if "multi_seed_summary" in entry:
                    vals.append(float(entry["multi_seed_summary"][m_key]))
                    errs.append(float(entry["multi_seed_summary"][s_key]))
                else:
                    vals.append(float(entry["stability_and_grouping"][fallback_key]["mean_spearman_rho"]))
                    errs.append(0.0)
            offset = (g_i - 1) * width
            ax.bar(
                x + offset,
                vals,
                width=width,
                yerr=errs,
                capsize=3,
                color=palette[g_i],
                edgecolor="white",
                label=g_name if idx == 0 else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_title(f"{ds_label}: Multi-Seed Cross-Fold SHAP Rank Stability", fontweight="bold")
        ax.set_ylabel("Mean Pairwise Fold Spearman rho (Mean ± SD)")
        ax.set_ylim(0.0, 1.08)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Attribution Unit",
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.06),
    )
    fig.tight_layout()
    _save_figure(fig, out_path)


def plot_faithfulness_deletion(
    ox_xai: dict[str, Any],
    sk_xai: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot cumulative positive-class probability drop under Top-k feature deletion."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)
    for ax, (ds_label, report) in zip(axes, [("Oxford_PD", ox_xai), ("Sakar_PD", sk_xai)]):
        for model_name, entry in report["models"].items():
            sf = entry["shap_faithfulness"]
            steps = np.arange(len(sf["mean_deletion_curve"]))
            ax.plot(steps, sf["mean_deletion_curve"], marker="o", linewidth=2, label=f"{model_name} (SHAP)")
            if "lime_faithfulness" in entry and model_name == "RandomForest":
                lf = entry["lime_faithfulness"]
                ax.plot(
                    steps,
                    lf["mean_deletion_curve"],
                    marker="s",
                    linestyle="--",
                    linewidth=1.8,
                    label=f"{model_name} (LIME)",
                )
        ref_model = "RandomForest" if "RandomForest" in report["models"] else next(iter(report["models"]))
        rand_curve = report["models"][ref_model]["shap_faithfulness"]["mean_random_curve"]
        ax.plot(
            np.arange(len(rand_curve)),
            rand_curve,
            color="#444444",
            linestyle=":",
            linewidth=2.0,
            label="Random Deletion Baseline",
        )
        ax.set_title(f"{ds_label}: Deletion Faithfulness (Higher Drop = More Faithful)", fontweight="bold")
        ax.set_xlabel("Top-k Attributed Features Masked to Mean (0.0)")
        ax.set_ylabel("Mean Probability Drop (Baseline - Masked)")
        ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    fig.tight_layout()
    _save_figure(fig, out_path)


def plot_cross_dataset_shift(
    transfer_rows: list[dict[str, Any]],
    shared_meta: pd.DataFrame,
    ox16: DatasetBundle,
    sk16: DatasetBundle,
    out_path: Path,
) -> None:
    """Visualize cross-dataset AUC, Youden threshold transfer recovery, and SMD shift."""
    _set_style()
    df_t = pd.DataFrame(transfer_rows)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # Panel A: Subject ROC-AUC across key scaling regimes with 95% subject-bootstrap CIs
    keep_modes = ["train_only_scaler", "robust_train_only_scaler", "per_cohort_transductive_scaler"]
    sub_a = df_t[df_t["scaling_mode"].isin(keep_modes)].copy()
    sub_a["Setting"] = (
        sub_a["direction"].str.replace("_to_", " → ")
        + " ("
        + sub_a["scaling_mode"].str.replace("_scaler", "").str.replace("train_only", "StdTrain").str.replace("robust_StdTrain", "RobustTrain").str.replace("per_cohort_transductive", "Transductive")
        + ")"
    )
    models_order = df_t["model"].unique().tolist()
    settings_order = sub_a["Setting"].unique().tolist()
    palette_a = sns.color_palette("coolwarm", n_colors=len(settings_order))
    has_ci = "subj_roc_auc_ci95_low" in sub_a.columns and "subj_roc_auc_ci95_high" in sub_a.columns
    x_a = np.arange(len(models_order))
    width_a = 0.80 / max(len(settings_order), 1)
    for s_idx, setting_label in enumerate(settings_order):
        s_rows = sub_a[sub_a["Setting"] == setting_label].set_index("model")
        vals = np.array([float(s_rows.loc[m, "subj_roc_auc"]) for m in models_order])
        offset = (s_idx - (len(settings_order) - 1) / 2.0) * width_a
        yerr = None
        if has_ci:
            lo = np.array([float(s_rows.loc[m, "subj_roc_auc_ci95_low"]) for m in models_order])
            hi = np.array([float(s_rows.loc[m, "subj_roc_auc_ci95_high"]) for m in models_order])
            yerr = [np.clip(vals - lo, 0.0, None), np.clip(hi - vals, 0.0, None)]
        axes[0].bar(
            x_a + offset,
            vals,
            width=width_a,
            yerr=yerr,
            capsize=1.8,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
            color=palette_a[s_idx],
            edgecolor="white",
            linewidth=0.4,
            label=setting_label,
        )
    axes[0].axhline(0.50, color="#666666", linestyle="--", linewidth=0.9)
    axes[0].set_ylim(0.0, 1.24)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(models_order, rotation=15)
    axes[0].set_xlabel("model")
    axes[0].set_title("A. Cross-Dataset Ranking (Subject ROC-AUC, 95% CI)", fontweight="bold")
    axes[0].set_ylabel("Subject-Level ROC-AUC")
    axes[0].legend(frameon=False, fontsize=6.6, ncol=1, loc="upper right")

    # Panel B: Fixed 0.5 threshold vs. In-Fold OOF Youden threshold on strict train_only
    sub_b = df_t[df_t["scaling_mode"].isin(["train_only_scaler", "robust_train_only_scaler"])].copy()
    sub_b["Label"] = sub_b["direction"].str.replace("_to_", "→") + " (" + sub_b["scaling_mode"].str.replace("_train_only_scaler", "").str.replace("train_only_scaler", "Std") + ")"
    melted = sub_b.melt(
        id_vars=["Label", "model"],
        value_vars=["subj_balanced_accuracy", "subj_youden_balanced_accuracy"],
        var_name="Threshold",
        value_name="BalAcc",
    )
    melted["Threshold"] = melted["Threshold"].map({
        "subj_balanced_accuracy": "Default 0.50 Cutoff",
        "subj_youden_balanced_accuracy": "In-Fold OOF Youden-J",
    })
    sns.barplot(data=melted, x="Label", y="BalAcc", hue="Threshold", palette=["#d95f02", "#1b9e77"], ax=axes[1])
    axes[1].axhline(0.50, color="#666666", linestyle="--", linewidth=0.9)
    axes[1].set_ylim(0.35, 0.90)
    axes[1].set_title("B. Cutoff Shift Recovery (Strict Train-Only)", fontweight="bold")
    axes[1].set_ylabel("Subject Balanced Accuracy")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper left")

    # Panel C: SMD cohort shift
    focus = ["PPE", "RPDE", "DFA", "HNR", "NHR", "Jitter_pct", "Shimmer"]
    shift_rows = []
    for col in focus:
        ox_vals = ox16.X[col].to_numpy()
        sk_vals = sk16.X[col].to_numpy()
        pooled_sd = np.sqrt(0.5 * (np.var(ox_vals, ddof=1) + np.var(sk_vals, ddof=1)))
        smd = (np.mean(sk_vals) - np.mean(ox_vals)) / max(pooled_sd, 1e-9)
        shift_rows.append({"Feature": col, "SMD": float(smd)})
    df_s = pd.DataFrame(shift_rows).sort_values("SMD")
    colors = ["#c0392b" if abs(v) > 1.0 else "#2980b9" for v in df_s["SMD"]]
    axes[2].barh(df_s["Feature"], df_s["SMD"], color=colors)
    axes[2].axvline(0.0, color="#333333", linewidth=0.9)
    axes[2].set_title("C. Inter-Cohort Shift (SMD: Sakar − Oxford)", fontweight="bold")
    axes[2].set_xlabel("Standardized Mean Difference")

    fig.tight_layout()
    _save_figure(fig, out_path)


def plot_faithfulness_sanity_and_gender(
    ox_xai: dict[str, Any],
    sk_xai: dict[str, Any],
    gender_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Insertion vs. Deletion/Group AOPC, Adebayo Sanity Drop, and Sakar Gender Ablation."""
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # Panel A: Deletion vs Insertion vs Group AOPC on Oxford & Sakar
    rows_a = []
    for ds_label, report in [("Oxford", ox_xai), ("Sakar", sk_xai)]:
        for model_name, entry in report["models"].items():
            ms = entry.get("multi_seed_summary", {})
            rows_a.append({
                "Cohort": ds_label,
                "Model": f"{ds_label}:{model_name}",
                "Deletion (0.0)": ms.get("shap_del_aopc_mean", entry["shap_faithfulness"]["mean_aopc_excess"]),
                "Insertion": ms.get("shap_ins_aopc_mean", entry["shap_faithfulness"]["mean_insertion_aopc_excess"]),
                "Grouped Family Del": ms.get("group_del_aopc_mean", entry["shap_faithfulness"]["mean_group_deletion_aopc_excess"]),
            })
    df_a = pd.DataFrame(rows_a)
    df_a_agg = df_a.groupby("Cohort")[["Deletion (0.0)", "Insertion", "Grouped Family Del"]].mean().reset_index()
    df_a_melt = df_a_agg.melt(id_vars="Cohort", var_name="Metric", value_name="AOPC_Excess")
    sns.barplot(data=df_a_melt, x="Cohort", y="AOPC_Excess", hue="Metric", palette=["#2b6cb0", "#38a169", "#805ad5"], ax=axes[0])
    axes[0].axhline(0.0, color="#333333", linewidth=0.8)
    axes[0].set_ylim(0.0, 0.215)
    axes[0].set_title("A. Multi-Metric Causal Faithfulness (5-Model Mean)", fontweight="bold")
    axes[0].set_ylabel("Excess AOPC Over Random Baseline")
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel B: Adebayo Label-Randomization Sanity Control
    rows_b = []
    for ds_label, report in [("Oxford", ox_xai), ("Sakar", sk_xai)]:
        for model_name, entry in report["models"].items():
            san = entry.get("randomization_sanity")
            if san:
                rows_b.append({"Label": f"{ds_label}\n{model_name}", "Regime": "Trained SHAP", "AOPC": san["trained_aopc_excess"]})
                rows_b.append({"Label": f"{ds_label}\n{model_name}", "Regime": "Randomized-Label SHAP", "AOPC": san["randomized_shap_on_trained_aopc_excess"]})
    df_b = pd.DataFrame(rows_b)
    # Focus on 3 representative core models across both cohorts for readability
    keep_b = ["Oxford\nLogReg", "Oxford\nRandomForest", "Oxford\nHistGB", "Sakar\nLogReg", "Sakar\nRandomForest", "Sakar\nHistGB"]
    df_b = df_b[df_b["Label"].isin(keep_b)]
    sns.barplot(data=df_b, x="Label", y="AOPC", hue="Regime", palette=["#0f3460", "#c0392b"], ax=axes[1])
    axes[1].axhline(0.0, color="#333333", linewidth=0.8)
    axes[1].set_ylim(-0.10, 0.56)
    axes[1].set_title("B. Weight/Label-Randomization Sanity Check", fontweight="bold")
    axes[1].set_ylabel("Deletion AOPC Excess")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", labelsize=7.8)
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel C: Sakar Gender Confounding Ablation (Subject-Wise 10-Seed BalAcc & ROC-AUC)
    g_melt = gender_df.melt(
        id_vars=["model", "feature_set"],
        value_vars=["subj_balanced_accuracy_mean", "subj_roc_auc_mean"],
        var_name="Metric",
        value_name="Score",
    )
    g_melt["Setting"] = g_melt["feature_set"] + " (" + g_melt["Metric"].map({
        "subj_balanced_accuracy_mean": "BalAcc",
        "subj_roc_auc_mean": "ROC-AUC",
    }) + ")"
    sns.barplot(data=g_melt, x="model", y="Score", hue="Setting", palette="Paired", ax=axes[2])
    axes[2].set_ylim(0.60, 1.03)
    axes[2].set_title("C. Sakar Confounder Ablation (With vs. Without Gender)", fontweight="bold")
    axes[2].set_ylabel("Subject-Level Score (10 Seeds)")
    axes[2].set_xlabel("Model")
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].legend(frameon=False, fontsize=6.8, loc="upper right")

    fig.tight_layout()
    _save_figure(fig, out_path)
