"""
Visualization utilities for evaluation results.

Generates plots for metric comparison across models and k values.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt


def plot_metrics_vs_k(
    ranking_results: pd.DataFrame,
    metrics: List[str] = None,
    save_path: Optional[str] = None,
):
    """Plot metric values across different k values for each model.

    Args:
        ranking_results: DataFrame from Evaluator.evaluate_ranking() with
            columns [Model, Metric, Value].
        metrics: List of metric base names to plot (e.g., ['Precision', 'Recall', 'NDCG']).
            If None, plots all @k metrics.
        save_path: If provided, save figure to this path.
    """
    # Extract @k metrics
    df = ranking_results.copy()
    at_k_mask = df["Metric"].str.contains("@")
    at_k_df = df[at_k_mask].copy()

    # Parse metric name and k value
    at_k_df["MetricBase"] = at_k_df["Metric"].str.split("@").str[0]
    at_k_df["k"] = at_k_df["Metric"].str.split("@").str[1].astype(int)

    if metrics is None:
        metrics = sorted(at_k_df["MetricBase"].unique())

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        metric_df = at_k_df[at_k_df["MetricBase"] == metric]
        for model_name in metric_df["Model"].unique():
            model_data = metric_df[metric_df["Model"] == model_name]
            model_data = model_data.sort_values("k")
            ax.plot(model_data["k"], model_data["Value"], "o-", label=model_name)

        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric}@k")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    plt.close(fig)
    return fig


def plot_user_group_performance(
    user_metrics: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """Plot performance comparison across user activity groups.

    Args:
        user_metrics: Dict mapping group_name → {metric_name: value}.
            e.g., {'<5 ratings': {'NDCG@10': 0.05}, '5-20 ratings': {'NDCG@10': 0.12}}
        save_path: If provided, save figure to this path.
    """
    groups = list(user_metrics.keys())
    if not groups:
        return None

    all_metrics = sorted(set(
        m for d in user_metrics.values() for m in d.keys()
    ))

    x = np.arange(len(groups))
    width = 0.8 / len(all_metrics)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, metric in enumerate(all_metrics):
        values = [user_metrics[g].get(metric, 0) for g in groups]
        offset = (i - len(all_metrics) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=metric, alpha=0.8)

    ax.set_xlabel("User Activity Group")
    ax.set_ylabel("Metric Value")
    ax.set_title("Performance by User Activity Level")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    plt.close(fig)
    return fig


def plot_model_comparison_bar(
    rating_results: pd.DataFrame,
    save_path: Optional[str] = None,
):
    """Bar chart comparing models on RMSE and MAE.

    Args:
        rating_results: DataFrame from Evaluator.evaluate_rating_prediction().
        save_path: If provided, save figure to this path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        ax.bar(rating_results["Model"], rating_results[metric], alpha=0.8)
        ax.set_ylabel(metric)
        ax.set_title(f"Model Comparison: {metric}")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    plt.close(fig)
    return fig
