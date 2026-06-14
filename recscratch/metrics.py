"""Standard recommender-system evaluation metrics.

Two groups of metrics:

* **Rating prediction** (compare predicted vs. true ratings): :func:`rmse`,
  :func:`mae`.
* **Top-N ranking** (compare a ranked recommendation list against the set of
  items a user actually liked): :func:`precision_at_k`, :func:`recall_at_k`,
  :func:`f1_at_k`, :func:`ndcg_at_k`, :func:`hit_rate_at_k`,
  :func:`average_precision_at_k`, plus catalogue :func:`coverage`.

Ranking functions accept ``recommended`` either as a list of item ids or as a
list of ``(item_id, score)`` tuples (the format returned by
``BaseRecommender.recommend``); ``relevant`` is any iterable of the relevant item
ids. All metrics use binary relevance.
"""

import numpy as np


# ----------------------------------------------------------------------
# rating-prediction metrics
# ----------------------------------------------------------------------
def rmse(y_true, y_pred):
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    """Mean absolute error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _ids(recommended):
    """Extract an ordered list of item ids from a recommendation list."""
    out = []
    for r in recommended:
        if isinstance(r, (tuple, list)):
            out.append(r[0])
        else:
            out.append(r)
    return out


# ----------------------------------------------------------------------
# top-N ranking metrics (per user)
# ----------------------------------------------------------------------
def precision_at_k(recommended, relevant, k):
    """Fraction of the top-``k`` recommendations that are relevant."""
    if k <= 0:
        return 0.0
    rec = _ids(recommended)[:k]
    relevant = set(relevant)
    hits = sum(1 for it in rec if it in relevant)
    return hits / k


def recall_at_k(recommended, relevant, k):
    """Fraction of the relevant items that appear in the top-``k``."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    rec = _ids(recommended)[:k]
    hits = sum(1 for it in rec if it in relevant)
    return hits / len(relevant)


def f1_at_k(recommended, relevant, k):
    """Harmonic mean of :func:`precision_at_k` and :func:`recall_at_k`."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def hit_rate_at_k(recommended, relevant, k):
    """1.0 if at least one relevant item is in the top-``k``, else 0.0.

    Averaging this across users gives the dataset Hit Rate @ k.
    """
    rec = _ids(recommended)[:k]
    relevant = set(relevant)
    return 1.0 if any(it in relevant for it in rec) else 0.0


def dcg_at_k(recommended, relevant, k):
    """Discounted cumulative gain at ``k`` with binary relevance."""
    rec = _ids(recommended)[:k]
    relevant = set(relevant)
    gains = np.array([1.0 if it in relevant else 0.0 for it in rec])
    if gains.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    return float(np.sum(gains * discounts))


def ndcg_at_k(recommended, relevant, k):
    """Normalized DCG at ``k`` (binary relevance)."""
    relevant = set(relevant)
    n_rel = min(len(relevant), k)
    if n_rel == 0:
        return 0.0
    ideal_discounts = 1.0 / np.log2(np.arange(2, n_rel + 2))
    idcg = float(np.sum(ideal_discounts))
    if idcg == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / idcg


def average_precision_at_k(recommended, relevant, k):
    """Average precision at ``k`` (the per-user term of MAP@k)."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    rec = _ids(recommended)[:k]
    hits = 0
    score = 0.0
    for rank, it in enumerate(rec, start=1):
        if it in relevant:
            hits += 1
            score += hits / rank
    denom = min(len(relevant), k)
    return score / denom if denom else 0.0


# ----------------------------------------------------------------------
# aggregate / catalogue metrics
# ----------------------------------------------------------------------
def map_at_k(recommended_per_user, relevant_per_user, k):
    """Mean average precision across users.

    ``recommended_per_user`` and ``relevant_per_user`` are dicts keyed by user id.
    """
    users = [u for u in recommended_per_user if relevant_per_user.get(u)]
    if not users:
        return 0.0
    return float(
        np.mean(
            [
                average_precision_at_k(
                    recommended_per_user[u], relevant_per_user[u], k
                )
                for u in users
            ]
        )
    )


def coverage(recommended_lists, catalog):
    """Catalogue coverage: fraction of all items that get recommended.

    Parameters
    ----------
    recommended_lists : iterable of recommendation lists
        Each element is one user's recommendations (item ids or ``(id, score)``).
    catalog : int or iterable
        The full item catalogue, either its size or a collection of item ids.
    """
    recommended = set()
    for lst in recommended_lists:
        recommended.update(_ids(lst))
    n_catalog = catalog if isinstance(catalog, int) else len(set(catalog))
    return len(recommended) / n_catalog if n_catalog else 0.0
