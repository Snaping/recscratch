"""
Cold start adapter: automatic fallback for cold-start scenarios.

Wraps a primary recommendation model with a fallback strategy that
activates when the primary model cannot generate recommendations
(e.g., new users or items with insufficient data).
"""

from typing import List, Tuple, Callable, Optional

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


def default_cold_start_detector(user_id, rating_matrix: RatingMatrix) -> bool:
    """Default detector: returns True if user is a cold-start user.

    A user is considered cold-start if they have fewer than 5 ratings
    in the training data.
    """
    if rating_matrix is None:
        return True
    items = rating_matrix.get_user_items(user_id)
    return len(items) < 5


class ColdStartAdapter(BaseRecommender):
    """Automatic fallback adapter for cold-start scenarios.

    Wraps a primary recommender with a fallback model. When the primary
    model cannot generate recommendations (detected by cold_start_detector),
    the adapter transparently switches to the fallback.

    Args:
        primary_model: The main recommendation model (e.g., UserKNN, SVD).
        fallback_model: The cold-start fallback model (e.g., ContentAttribute,
            Demographic, or MostPop).
        cold_start_detector: Callable(user_id, rating_matrix) → bool.
            Returns True if the user is a cold-start user.
        min_ratings: Minimum number of ratings for a user to be considered
            warm. Used only if cold_start_detector is None.
    """

    def __init__(
        self,
        primary_model: BaseRecommender,
        fallback_model: BaseRecommender,
        cold_start_detector: Callable = None,
        min_ratings: int = 5,
    ):
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.min_ratings = min_ratings
        self._rating_matrix = None
        self._fallback_count = 0
        self._total_count = 0

        if cold_start_detector is not None:
            self._detector = cold_start_detector
        else:
            def _detect(user_id, rm):
                if rm is None:
                    return True
                return len(rm.get_user_items(user_id)) < self.min_ratings
            self._detector = _detect

    def fit(self, data: RatingMatrix) -> None:
        """Fit both primary and fallback models."""
        self._rating_matrix = data
        # Primary model should already be fitted; just store reference
        # Fallback model should already be fitted too

    def _is_cold_start(self, user_id) -> bool:
        """Check if a user is a cold-start user."""
        return self._detector(user_id, self._rating_matrix)

    def predict(self, user_id, item_id) -> float:
        """Predict using primary or fallback model."""
        self._total_count += 1
        if self._is_cold_start(user_id):
            self._fallback_count += 1
            return self.fallback_model.predict(user_id, item_id)
        return self.primary_model.predict(user_id, item_id)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend using primary model, falling back for cold-start users."""
        self._total_count += 1

        if self._is_cold_start(user_id):
            self._fallback_count += 1
            recs = self.fallback_model.recommend(user_id, top_k, exclude_seen)
            if recs:
                return recs
            # If fallback also fails, try primary as last resort
            return self.primary_model.recommend(user_id, top_k, exclude_seen)

        recs = self.primary_model.recommend(user_id, top_k, exclude_seen)
        if not recs:
            # Primary returned empty → fallback
            self._fallback_count += 1
            return self.fallback_model.recommend(user_id, top_k, exclude_seen)
        return recs

    @property
    def fallback_rate(self) -> float:
        """Fraction of requests that used the fallback model."""
        if self._total_count == 0:
            return 0.0
        return self._fallback_count / self._total_count

    def reset_stats(self) -> None:
        """Reset fallback usage counters."""
        self._fallback_count = 0
        self._total_count = 0

    @property
    def name(self) -> str:
        return (
            f"ColdStartAdapter(primary={self.primary_model.name}, "
            f"fallback={self.fallback_model.name})"
        )
