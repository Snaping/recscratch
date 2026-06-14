"""
Base recommender abstract class.

All recommendation models inherit from BaseRecommender and implement
the fit/predict/recommend interface.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import numpy as np


class BaseRecommender(ABC):
    """Abstract base class for all recommendation models."""

    @abstractmethod
    def fit(self, data) -> None:
        """Train the model on rating data.

        Args:
            data: A RatingMatrix instance or other model-specific input.
        """
        pass

    @abstractmethod
    def predict(self, user_id, item_id) -> float:
        """Predict the rating for a single user-item pair.

        Args:
            user_id: Original user identifier.
            item_id: Original item identifier.

        Returns:
            Predicted rating (float). Returns 0.0 if prediction is impossible.
        """
        pass

    @abstractmethod
    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Generate top-k item recommendations for a user.

        Args:
            user_id: Original user identifier.
            top_k: Number of items to recommend.
            exclude_seen: If True, exclude items the user has already rated.

        Returns:
            List of (item_id, predicted_score) tuples, sorted by score descending.
        """
        pass

    def predict_batch(self, pairs: List[Tuple]) -> List[float]:
        """Predict ratings for a batch of user-item pairs.

        Args:
            pairs: List of (user_id, item_id) tuples.

        Returns:
            List of predicted ratings.
        """
        return [self.predict(u, i) for u, i in pairs]

    @property
    def name(self) -> str:
        """Human-readable name of the model."""
        return self.__class__.__name__

    def __repr__(self) -> str:
        return f"<{self.name}>"
