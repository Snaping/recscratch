"""Hybrid recommenders that combine several base models (Req 3).

Three classic combination strategies, all implementing
:class:`~recscratch.base.BaseRecommender` so they can be evaluated and even
nested like any other model:

* :class:`WeightedHybrid` - *score-level* fusion. Each model's candidate scores
  are min-max normalized **per user** (so models on different score scales are
  comparable), then linearly combined with per-model weights.
* :class:`SwitchingHybrid` - *model selection*. A condition picks exactly one
  model to answer for a given user (default: route sparse/cold users to the
  first model and active users to the second, by training rating count).
* :class:`BordaCountHybrid` - *rank-level* fusion. Each model contributes Borda
  points ``(n - rank)`` for the items in its ranked list; points are summed
  across models and the merged ranking is returned.

All three take a list of **already-constructed** base models. Calling
:meth:`fit` will train any sub-model that has not been fitted yet (a model whose
``rating_matrix_`` is still ``None``); already-fitted models are left untouched,
so an expensive model such as :class:`~recscratch.matrix_factorization.MatrixFactorization`
can be trained once and reused across several hybrids.
"""

import numpy as np

from recscratch.base import BaseRecommender


class _Hybrid(BaseRecommender):
    """Shared plumbing for the hybrid combiners."""

    def __init__(self, models):
        models = list(models)
        if not models:
            raise ValueError("a hybrid needs at least one base model")
        self.models = models

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        for m in self.models:
            # only train sub-models that were not fitted already
            if getattr(m, "rating_matrix_", None) is None:
                m.fit(rating_matrix)
        return self

    def predict(self, user_id, item_id):
        """Default rating estimate: the mean of the sub-models' predictions."""
        return float(np.mean([m.predict(user_id, item_id) for m in self.models]))

    def recommend(self, user_id, k=10, exclude_seen=True):  # pragma: no cover
        raise NotImplementedError


class WeightedHybrid(_Hybrid):
    """Linear score-level fusion of several models.

    Parameters
    ----------
    models : list of BaseRecommender
        The base models to combine.
    weights : sequence of float, optional
        Per-model weights. Defaults to equal weights. They are normalized to sum
        to 1 so :meth:`predict` returns a proper weighted average on the rating
        scale.
    n_candidates : int, optional
        How many candidates to pull from each model before fusing. Defaults to
        ``max(5 * k, 50)`` at call time.
    """

    def __init__(self, models, weights=None, n_candidates=None):
        super().__init__(models)
        if weights is None:
            w = np.ones(len(self.models), dtype=float)
        else:
            w = np.asarray(list(weights), dtype=float)
            if len(w) != len(self.models):
                raise ValueError("weights must match the number of models")
        total = w.sum()
        self.weights = (w / total) if total > 0 else np.ones_like(w) / len(w)
        self.n_candidates = n_candidates

    def predict(self, user_id, item_id):
        return float(
            sum(
                w * m.predict(user_id, item_id)
                for m, w in zip(self.models, self.weights)
            )
        )

    def recommend(self, user_id, k=10, exclude_seen=True):
        n_cand = self.n_candidates or max(5 * k, 50)
        merged = {}
        for m, w in zip(self.models, self.weights):
            recs = m.recommend(user_id, k=n_cand, exclude_seen=exclude_seen)
            if not recs:
                continue
            scores = np.array([s for _, s in recs], dtype=float)
            lo = float(scores.min())
            span = float(scores.max()) - lo
            for iid, s in recs:
                # per-user min-max so models on different scales are comparable
                norm = (s - lo) / span if span > 0 else 1.0
                merged[iid] = merged.get(iid, 0.0) + w * norm
        if exclude_seen:
            seen = self.seen_items(user_id)
            merged = {i: v for i, v in merged.items() if i not in seen}
        ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
        return [(i, float(v)) for i, v in ranked[:k]]


class SwitchingHybrid(_Hybrid):
    """Pick a single model per user (model selection).

    Parameters
    ----------
    models : list of BaseRecommender
        Candidate models. With the default condition this must be exactly two,
        ordered ``[sparse_model, dense_model]``.
    condition : callable, optional
        ``condition(user_id) -> int`` returning the index of the model to use.
        If omitted, a built-in rule routes users with fewer than ``threshold``
        training ratings to ``models[0]`` and the rest to ``models[1]``.
    threshold : int
        Training rating-count cut-off for the default condition.
    """

    def __init__(self, models, condition=None, threshold=5):
        super().__init__(models)
        self.condition = condition
        self.threshold = threshold

    def fit(self, rating_matrix):
        super().fit(rating_matrix)
        self._activity = rating_matrix.user_activity().to_dict()
        return self

    def _select(self, user_id):
        if self.condition is not None:
            return self.models[self.condition(user_id)]
        if len(self.models) != 2:
            raise ValueError(
                "the default switching condition needs exactly 2 models "
                "[sparse, dense]; pass a custom `condition` otherwise"
            )
        activity = self._activity.get(user_id, 0)
        return self.models[1] if activity >= self.threshold else self.models[0]

    def predict(self, user_id, item_id):
        return float(self._select(user_id).predict(user_id, item_id))

    def recommend(self, user_id, k=10, exclude_seen=True):
        return self._select(user_id).recommend(
            user_id, k=k, exclude_seen=exclude_seen
        )


class BordaCountHybrid(_Hybrid):
    """Rank-level fusion via Borda count.

    Each model ranks up to ``k_each`` items; an item at 0-based rank ``r`` in a
    list of length ``n`` earns ``n - r`` points. Points are summed across models
    and the highest totals are returned. Because it uses only ranks, it is robust
    to models whose raw scores live on very different scales.

    Parameters
    ----------
    models : list of BaseRecommender
        The base models to combine.
    k_each : int
        How many ranked items to take from each model before scoring.
    """

    def __init__(self, models, k_each=50):
        super().__init__(models)
        self.k_each = k_each

    def recommend(self, user_id, k=10, exclude_seen=True):
        points = {}
        for m in self.models:
            recs = m.recommend(user_id, k=self.k_each, exclude_seen=exclude_seen)
            n = len(recs)
            for rank, (iid, _score) in enumerate(recs):
                points[iid] = points.get(iid, 0.0) + (n - rank)
        if exclude_seen:
            seen = self.seen_items(user_id)
            points = {i: p for i, p in points.items() if i not in seen}
        ranked = sorted(points.items(), key=lambda kv: kv[1], reverse=True)
        return [(i, float(p)) for i, p in ranked[:k]]
