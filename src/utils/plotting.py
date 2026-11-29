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
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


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
    fig.savefig(out_path)
    plt.close(fig)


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
    g.savefig(out_path)
    plt.close(g.fig)


def plot_xai_stability_comparison(
    ox_xai: dict[str, Any],
    sk_xai: dict[str, Any],
    out_path: Path,
) -> None:
    """Compare raw feature vs. correlation-cluster vs. physiological-family SHAP fold stability."""
    _set_style()
    rows = []
    for ds_label, report in [("Oxford_PD", ox_xai), ("Sakar_PD", sk_xai)]:
        for model_name, entry in report["models"].items():
            sg = entry["stability_and_grouping"]
            rows.append({
                "Dataset": ds_label,
                "Model": model_name,
                "Granularity": "Raw Features",
                "Spearman_Rho": sg["raw_features"]["mean_spearman_rho"],
                "TopK_Jaccard": sg["raw_features"]["top5_jaccard_mean"],
            })
            rows.append({
                "Dataset": ds_label,
                "Model": model_name,
                "Granularity": "Corr. Clusters",
                "Spearman_Rho": sg["correlation_clusters"]["mean_spearman_rho"],
                "TopK_Jaccard": sg["correlation_clusters"]["top3_jaccard_mean"],
            })
            rows.append({
                "Dataset": ds_label,
                "Model": model_name,
                "Granularity": "Acoustic Families",
                "Spearman_Rho": sg["physiological_families"]["mean_spearman_rho"],
                "TopK_Jaccard": sg["physiological_families"]["top3_jaccard_mean"],
            })
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), sharey=True)
    for idx, (ax, ds_label) in enumerate(zip(axes, ["Oxford_PD", "Sakar_PD"])):
        sub = df[df["Dataset"] == ds_label]
        sns.barplot(
            data=sub,
            x="Model",
            y="Spearman_Rho",
            hue="Granularity",
            palette="viridis",
            ax=ax,
        )
        ax.set_title(f"{ds_label}: Cross-Fold SHAP Rank Stability", fontweight="bold")
        ax.set_ylabel("Mean Pairwise Fold Spearman rho")
        ax.set_ylim(0.0, 1.05)
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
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
    fig.savefig(out_path)
    plt.close(fig)


def plot_faithfulness_deletion(
    ox_xai: dict[str, Any],
    sk_xai: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot cumulative positive-class probability drop under Top-k feature deletion."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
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
        # Plot average random baseline from RandomForest fold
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
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cross_dataset_shift(
    transfer_rows: list[dict[str, Any]],
    shared_meta: pd.DataFrame,
    ox16: DatasetBundle,
    sk16: DatasetBundle,
    out_path: Path,
) -> None:
    """Visualize cross-dataset transfer performance and PPE/Jitter distributional shift."""
    _set_style()
    df_t = pd.DataFrame(transfer_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Subject-level ROC-AUC across directions and scaling policies
    df_t["Setting"] = df_t["direction"].str.replace("_to_", " → ") + " (" + df_t["scaling_mode"].str.replace("_scaler", "") + ")"
    sns.barplot(data=df_t, x="model", y="subj_roc_auc", hue="Setting", palette="coolwarm", ax=axes[0])
    axes[0].axhline(0.50, color="#666666", linestyle="--", linewidth=0.9)
    axes[0].set_ylim(0.0, 1.15)
    axes[0].set_title("Cross-Dataset Transfer (16 Shared Features, Subject ROC-AUC)", fontweight="bold")
    axes[0].set_ylabel("Subject-Level ROC-AUC")
    axes[0].set_xlabel("Model")
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")

    # Right: Normalized cohort shift on key shared descriptors (PPE vs Jitter_pct vs HNR vs RPDE)
    focus = ["PPE", "RPDE", "DFA", "HNR", "NHR", "Jitter_pct", "Shimmer"]
    shift_rows = []
    for col in focus:
        ox_vals = ox16.X[col].to_numpy()
        sk_vals = sk16.X[col].to_numpy()
        pooled_sd = np.sqrt(0.5 * (np.var(ox_vals, ddof=1) + np.var(sk_vals, ddof=1)))
        smd = (np.mean(sk_vals) - np.mean(ox_vals)) / max(pooled_sd, 1e-9)
        shift_rows.append({"Feature": col, "SMD_Sakar_minus_Oxford": float(smd)})
    df_s = pd.DataFrame(shift_rows).sort_values("SMD_Sakar_minus_Oxford")
    colors = ["#c0392b" if abs(v) > 1.0 else "#2980b9" for v in df_s["SMD_Sakar_minus_Oxford"]]
    axes[1].barh(df_s["Feature"], df_s["SMD_Sakar_minus_Oxford"], color=colors)
    axes[1].axvline(0.0, color="#333333", linewidth=0.9)
    axes[1].set_title("Inter-Cohort Distribution Shift (Standardized Mean Diff.)", fontweight="bold")
    axes[1].set_xlabel("SMD (Sakar minus Oxford)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
