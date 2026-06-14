"""
Evaluation metrics for recommendation systems.

Covers both rating prediction (RMSE, MAE) and ranking metrics
(Precision@k, Recall@k, NDCG@k, Hit Rate, MRR, Coverage).
"""

import numpy as np
from typing import List, Set


# ================================================================== #
#  Rating Prediction Metrics
# ================================================================== #

def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


# ================================================================== #
#  Ranking Metrics
# ================================================================== #

def precision_at_k(ground_truth: List, recommended: List, k: int) -> float:
    """Precision at position k.

    Args:
        ground_truth: List of relevant item IDs.
        recommended: List of recommended item IDs (ordered by score).
        k: Cutoff position.
    """
    if k == 0:
        return 0.0
    rec_k = recommended[:k]
    gt_set = set(ground_truth)
    hits = sum(1 for item in rec_k if item in gt_set)
    return hits / k


def recall_at_k(ground_truth: List, recommended: List, k: int) -> float:
    """Recall at position k.

    Args:
        ground_truth: List of relevant item IDs.
        recommended: List of recommended item IDs (ordered by score).
        k: Cutoff position.
    """
    if len(ground_truth) == 0:
        return 0.0
    rec_k = recommended[:k]
    gt_set = set(ground_truth)
    hits = sum(1 for item in rec_k if item in gt_set)
    return hits / len(gt_set)


def _dcg_at_k(relevance: List[float], k: int) -> float:
    """Discounted Cumulative Gain at k."""
    relevance = np.asarray(relevance[:k], dtype=np.float64)
    if relevance.size == 0:
        return 0.0
    # DCG = r[0] + sum(r[i] / log2(i+2)) for i >= 1
    discounts = np.log2(np.arange(2, relevance.size + 2))
    return float(relevance[0] + np.sum(relevance[1:] / discounts))


def ndcg_at_k(ground_truth: List, recommended: List, k: int) -> float:
    """Normalized Discounted Cumulative Gain at k.

    Uses binary relevance (1 if item is in ground_truth, 0 otherwise).
    """
    gt_set = set(ground_truth)
    rec_k = recommended[:k]

    # Binary relevance vector
    relevance = [1.0 if item in gt_set else 0.0 for item in rec_k]
    dcg = _dcg_at_k(relevance, k)

    # Ideal DCG: all relevant items at top positions
    n_relevant = min(len(ground_truth), k)
    ideal_relevance = [1.0] * n_relevant + [0.0] * (k - n_relevant)
    idcg = _dcg_at_k(ideal_relevance, k)

    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def hit_rate_at_k(ground_truth: List, recommended: List, k: int) -> float:
    """Hit Rate at k: 1 if at least one relevant item is in top-k, else 0."""
    gt_set = set(ground_truth)
    rec_k = recommended[:k]
    return 1.0 if any(item in gt_set for item in rec_k) else 0.0


def mrr(ground_truth: List, recommended: List) -> float:
    """Mean Reciprocal Rank for a single query.

    Returns 1/rank of the first relevant item, or 0 if none found.
    """
    gt_set = set(ground_truth)
    for i, item in enumerate(recommended):
        if item in gt_set:
            return 1.0 / (i + 1)
    return 0.0


def coverage(all_recommended: Set, total_items: int) -> float:
    """Catalog coverage: fraction of items that appear in any recommendation.

    Args:
        all_recommended: Set of all item IDs that were recommended across all users.
        total_items: Total number of items in the catalog.
    """
    if total_items == 0:
        return 0.0
    return len(all_recommended) / total_items


# ================================================================== #
#  Batch evaluation helpers
# ================================================================== #

def evaluate_ranking_for_users(
    user_ground_truth: dict,
    user_recommendations: dict,
    k_values: List[int] = None,
) -> dict:
    """Evaluate ranking metrics averaged over all users.

    Args:
        user_ground_truth: {user_id: [relevant_item_ids]}
        user_recommendations: {user_id: [(item_id, score), ...]}
        k_values: List of k values to evaluate at.

    Returns:
        Dict of metric_name → value, e.g.:
        {'Precision@5': 0.12, 'Recall@5': 0.08, 'NDCG@5': 0.10, ...}
    """
    if k_values is None:
        k_values = [5, 10, 20]

    results = {}
    all_recommended = set()
    n_users = len(user_ground_truth)

    for k in k_values:
        precisions, recalls, ndcgs, hit_rates = [], [], [], []
        for user_id, gt in user_ground_truth.items():
            recs = user_recommendations.get(user_id, [])
            rec_ids = [r[0] for r in recs]
            all_recommended.update(rec_ids)

            if not gt:
                continue
            precisions.append(precision_at_k(gt, rec_ids, k))
            recalls.append(recall_at_k(gt, rec_ids, k))
            ndcgs.append(ndcg_at_k(gt, rec_ids, k))
            hit_rates.append(hit_rate_at_k(gt, rec_ids, k))

        if n_users > 0:
            results[f"Precision@{k}"] = np.mean(precisions) if precisions else 0.0
            results[f"Recall@{k}"] = np.mean(recalls) if recalls else 0.0
            results[f"NDCG@{k}"] = np.mean(ndcgs) if ndcgs else 0.0
            results[f"HitRate@{k}"] = np.mean(hit_rates) if hit_rates else 0.0

    # MRR (not k-dependent)
    mrrs = []
    for user_id, gt in user_ground_truth.items():
        recs = user_recommendations.get(user_id, [])
        rec_ids = [r[0] for r in recs]
        if gt:
            mrrs.append(mrr(gt, rec_ids))
    results["MRR"] = np.mean(mrrs) if mrrs else 0.0

    return results
