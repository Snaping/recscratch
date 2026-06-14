"""
Hybrid recommendation strategies.

Combines multiple base recommender models using different fusion approaches:
- Weighted Hybrid: linear weighted score fusion
- Switching Hybrid: condition-based model selection
- Borda Count Hybrid: rank-based voting fusion
"""

import numpy as np
from typing import List, Tuple, Dict, Callable, Optional
from collections import defaultdict

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class WeightedHybrid(BaseRecommender):
    """Linear weighted score fusion of multiple models.

    Combines predicted scores from multiple models using weighted average:
        score(item) = sum(w_i * model_i.predict(user, item))

    Args:
        models: List of fitted BaseRecommender instances.
        weights: List of weights corresponding to each model.
            Will be normalized to sum to 1.
    """

    def __init__(self, models: List[BaseRecommender], weights: List[float]):
        if len(models) != len(weights):
            raise ValueError("Number of models must match number of weights.")
        self.models = models
        # Normalize weights
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        """Store reference to rating data (models should already be fitted)."""
        self._rating_matrix = data

    def predict(self, user_id, item_id) -> float:
        """Weighted average of individual model predictions."""
        score = 0.0
        for model, weight in zip(self.models, self.weights):
            score += weight * model.predict(user_id, item_id)
        return score

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Combine recommendations from all models using weighted scores."""
        item_scores = defaultdict(float)

        for model, weight in zip(self.models, self.weights):
            # Get a generous candidate list from each model
            recs = model.recommend(user_id, top_k=top_k * 3, exclude_seen=exclude_seen)
            for item_id, score in recs:
                item_scores[item_id] += weight * score

        # Sort by combined score
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_k]

    @property
    def name(self) -> str:
        model_names = [m.name for m in self.models]
        return f"WeightedHybrid({model_names}, w={self.weights})"


class SwitchingHybrid(BaseRecommender):
    """Condition-based model selection.

    Routes each recommendation request to the most appropriate model
    based on a selector function.

    Args:
        models: Dict mapping model name → fitted BaseRecommender.
        selector_fn: Callable(user_id, context_dict) → model_name.
            Selects which model to use for a given user.
        default_model: Name of the fallback model if selector returns an
            invalid name.
    """

    def __init__(
        self,
        models: Dict[str, BaseRecommender],
        selector_fn: Callable,
        default_model: str = None,
    ):
        self.models = models
        self.selector_fn = selector_fn
        self.default_model = default_model or next(iter(models))
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        self._rating_matrix = data

    def _select_model(self, user_id) -> BaseRecommender:
        """Select model using the selector function."""
        context = {}
        if self._rating_matrix:
            user_items = self._rating_matrix.get_user_items(user_id)
            context["n_ratings"] = len(user_items)
            context["user_id"] = user_id

        model_name = self.selector_fn(user_id, context)
        if model_name not in self.models:
            model_name = self.default_model
        return self.models[model_name]

    def predict(self, user_id, item_id) -> float:
        model = self._select_model(user_id)
        return model.predict(user_id, item_id)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        model = self._select_model(user_id)
        return model.recommend(user_id, top_k, exclude_seen)

    @property
    def name(self) -> str:
        return f"SwitchingHybrid({list(self.models.keys())})"


class BordaCountHybrid(BaseRecommender):
    """Rank-based Borda Count fusion.

    Each model provides a ranked list of recommendations. Items receive
    points based on their rank position: rank 1 gets N points, rank 2
    gets N-1, etc. (where N = number of candidates). Points are summed
    across models.

    Args:
        models: List of fitted BaseRecommender instances.
    """

    def __init__(self, models: List[BaseRecommender]):
        self.models = models
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        self._rating_matrix = data

    def predict(self, user_id, item_id) -> float:
        """Average rank-based score across models."""
        total_score = 0.0
        for model in self.models:
            recs = model.recommend(user_id, top_k=100, exclude_seen=True)
            rec_ids = [r[0] for r in recs]
            if item_id in rec_ids:
                rank = rec_ids.index(item_id)
                total_score += len(rec_ids) - rank
            # Items not in top-100 get 0 from this model
        return total_score / len(self.models) if self.models else 0.0

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Fuse rankings from all models using Borda Count."""
        item_scores = defaultdict(float)

        for model in self.models:
            recs = model.recommend(user_id, top_k=top_k * 5, exclude_seen=exclude_seen)
            n = len(recs)
            for rank, (item_id, _) in enumerate(recs):
                # Borda score: higher rank → more points
                item_scores[item_id] += (n - rank)

        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_k]

    @property
    def name(self) -> str:
        model_names = [m.name for m in self.models]
        return f"BordaCountHybrid({model_names})"
