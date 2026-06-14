"""
Non-personalized recommendation baselines.

MeanRating: predicts a user's mean rating.
MostPop: recommends the most popular items.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple
from collections import Counter

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class MeanRating(BaseRecommender):
    """Predicts each user's average rating from training data."""

    def __init__(self):
        self._user_means = {}
        self._global_mean = 0.0
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        """Compute per-user mean ratings."""
        self._rating_matrix = data
        self._global_mean = float(data.df["rating"].mean())

        for user_id in data.df["userid"].unique():
            user_ratings = data.df.loc[data.df["userid"] == user_id, "rating"]
            self._user_means[user_id] = float(user_ratings.mean())

    def predict(self, user_id, item_id) -> float:
        """Return the user's mean rating."""
        return self._user_means.get(user_id, self._global_mean)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Return items with highest mean rating prediction (all same score)."""
        rm = self._rating_matrix
        if rm is None:
            return []

        seen = set()
        if exclude_seen and user_id in rm.user_to_idx:
            for item_id, _ in rm.get_user_items(user_id):
                seen.add(item_id)

        all_items = set(rm.item_id_map.values())
        candidates = all_items - seen
        score = self._user_means.get(user_id, self._global_mean)

        # All candidates get the same score; return top_k arbitrarily
        results = [(item, score) for item in list(candidates)[:top_k]]
        return results

    @property
    def name(self) -> str:
        return "MeanRating"


class MostPop(BaseRecommender):
    """Recommends the most popular (most-rated) items."""

    def __init__(self):
        self._item_counts = Counter()
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        """Count item occurrences in training data."""
        self._rating_matrix = data
        self._item_counts = Counter(data.df["itemid"].values)

    def predict(self, user_id, item_id) -> float:
        """Return the item's popularity count as a score."""
        return float(self._item_counts.get(item_id, 0))

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend most popular items the user hasn't seen."""
        rm = self._rating_matrix
        seen = set()
        if exclude_seen and rm is not None and user_id in rm.user_to_idx:
            for item_id, _ in rm.get_user_items(user_id):
                seen.add(item_id)

        # Sort items by count
        sorted_items = self._item_counts.most_common()
        results = []
        for item_id, count in sorted_items:
            if item_id not in seen:
                results.append((item_id, float(count)))
                if len(results) >= top_k:
                    break
        return results

    @property
    def name(self) -> str:
        return "MostPop"
