"""Evaluation framework: metrics, evaluator, and visualization."""

from recscratch.evaluation.evaluator import Evaluator
from recscratch.evaluation.metrics import (
    rmse, mae,
    precision_at_k, recall_at_k, ndcg_at_k,
    hit_rate_at_k, mrr, coverage,
)
from recscratch.evaluation.visualization import (
    plot_metrics_vs_k,
    plot_user_group_performance,
    plot_model_comparison_bar,
)
