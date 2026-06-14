"""
User-based K-Nearest Neighbors collaborative filtering.

Refactored from the original memory_based.py UserKNN to use vectorized
similarity computation and the BaseRecommender interface.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix
from recscratch.data import similarity as sim_module


class UserKNN(BaseRecommender):
    """User-based collaborative filtering using K nearest neighbors.

    Args:
        k: Number of nearest neighbors to consider.
        similarity: Similarity function name ('cosine', 'pearson', 'jaccard',
                    'adjusted_cosine') or a callable.
    """

    def __init__(self, k: int = 20, similarity: str = "cosine"):
        self.k = k
        self.similarity_name = similarity
        self._sim_matrix = None
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        """Compute user-user similarity matrix from training data."""
        self._rating_matrix = data

        if isinstance(self.similarity_name, str):
            sim_fn = sim_module.SIMILARITY_FUNCTIONS[self.similarity_name]
        else:
            sim_fn = self.similarity_name

        self._sim_matrix = sim_fn(data.sparse_matrix, axis="user")

    def predict(self, user_id, item_id) -> float:
        """Predict rating using weighted average of K nearest neighbors."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx or item_id not in rm.item_to_idx:
            return 0.0

        uidx = rm.user_to_idx[user_id]
        iidx = rm.item_to_idx[item_id]

        # Get similarities to all other users
        sims = self._sim_matrix[uidx].copy()
        sims[uidx] = 0  # exclude self

        # Find users who rated this item
        item_col = rm.sparse_matrix[:, iidx].toarray().flatten()
        rated_mask = item_col != 0

        # Only consider users who rated the item
        valid_sims = sims * rated_mask
        # Take top-K neighbors
        top_k_indices = np.argsort(np.abs(valid_sims))[-self.k:]

        numerator = 0.0
        denominator = 0.0
        for neighbor_idx in top_k_indices:
            s = valid_sims[neighbor_idx]
            if s != 0:
                r = item_col[neighbor_idx]
                numerator += s * r
                denominator += abs(s)

        if denominator == 0:
            return float(rm.df["rating"].mean())  # fallback to global mean
        return float(numerator / denominator)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend items based on user-user collaborative filtering."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx:
            return []

        uidx = rm.user_to_idx[user_id]

        # Items the user has already rated
        user_row = rm.sparse_matrix[uidx].toarray().flatten()
        seen_items = set(np.where(user_row != 0)[0])

        # Get top-K similar users
        sims = self._sim_matrix[uidx].copy()
        sims[uidx] = 0
        top_user_indices = np.argsort(np.abs(sims))[-self.k:][::-1]

        # Aggregate weighted ratings for candidate items
        scores = np.zeros(rm.n_items)
        sim_sums = np.zeros(rm.n_items)

        for neighbor_idx in top_user_indices:
            s = sims[neighbor_idx]
            if s == 0:
                continue
            neighbor_row = rm.sparse_matrix[neighbor_idx].toarray().flatten()
            mask = neighbor_row != 0
            scores[mask] += s * neighbor_row[mask]
            sim_sums[mask] += abs(s)

        # Compute predicted ratings
        valid = sim_sums > 0
        predicted = np.zeros(rm.n_items)
        predicted[valid] = scores[valid] / sim_sums[valid]

        if exclude_seen:
            predicted[list(seen_items)] = -np.inf

        # Return top-k
        top_indices = np.argsort(predicted)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if predicted[idx] == -np.inf:
                break
            results.append((rm.item_id_map[idx], float(predicted[idx])))

        return results

    @property
    def name(self) -> str:
        return f"UserKNN(k={self.k}, sim={self.similarity_name})"
