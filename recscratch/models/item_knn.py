"""
Item-based K-Nearest Neighbors collaborative filtering.

Refactored from the original memory_based.py ItemKNN to use vectorized
similarity computation and the BaseRecommender interface.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix
from recscratch.data import similarity as sim_module


class ItemKNN(BaseRecommender):
    """Item-based collaborative filtering using K nearest neighbors.

    Args:
        k: Number of nearest neighbor items to consider.
        similarity: Similarity function name ('cosine', 'pearson', 'jaccard',
                    'adjusted_cosine') or a callable.
    """

    def __init__(self, k: int = 20, similarity: str = "cosine"):
        self.k = k
        self.similarity_name = similarity
        self._sim_matrix = None
        self._rating_matrix = None

    def fit(self, data: RatingMatrix) -> None:
        """Compute item-item similarity matrix from training data."""
        self._rating_matrix = data

        if isinstance(self.similarity_name, str):
            sim_fn = sim_module.SIMILARITY_FUNCTIONS[self.similarity_name]
        else:
            sim_fn = self.similarity_name

        self._sim_matrix = sim_fn(data.sparse_matrix, axis="item")

    def predict(self, user_id, item_id) -> float:
        """Predict rating using weighted average of K nearest neighbor items."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx or item_id not in rm.item_to_idx:
            return 0.0

        uidx = rm.user_to_idx[user_id]
        iidx = rm.item_to_idx[item_id]

        # Get similarities to all other items
        sims = self._sim_matrix[iidx].copy()
        sims[iidx] = 0  # exclude self

        # Get user's ratings
        user_row = rm.sparse_matrix[uidx].toarray().flatten()
        rated_mask = user_row != 0

        # Only consider items the user has rated
        valid_sims = sims * rated_mask
        # Take top-K neighbors
        top_k_indices = np.argsort(np.abs(valid_sims))[-self.k:]

        numerator = 0.0
        denominator = 0.0
        for neighbor_idx in top_k_indices:
            s = valid_sims[neighbor_idx]
            if s != 0:
                r = user_row[neighbor_idx]
                numerator += s * r
                denominator += abs(s)

        if denominator == 0:
            return float(rm.df["rating"].mean())
        return float(numerator / denominator)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend items based on item-item collaborative filtering."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx:
            return []

        uidx = rm.user_to_idx[user_id]
        user_row = rm.sparse_matrix[uidx].toarray().flatten()
        seen_items = set(np.where(user_row != 0)[0])

        # For each candidate item, predict the rating
        predicted = np.zeros(rm.n_items)
        for candidate_iidx in range(rm.n_items):
            if exclude_seen and candidate_iidx in seen_items:
                predicted[candidate_iidx] = -np.inf
                continue

            # Similarities to items the user has rated
            sims = self._sim_matrix[candidate_iidx]
            valid_sims = sims * (user_row != 0)
            # Exclude self
            valid_sims[candidate_iidx] = 0

            top_k_indices = np.argsort(np.abs(valid_sims))[-self.k:]

            numerator = 0.0
            denominator = 0.0
            for neighbor_idx in top_k_indices:
                s = valid_sims[neighbor_idx]
                if s != 0:
                    r = user_row[neighbor_idx]
                    numerator += s * r
                    denominator += abs(s)

            if denominator > 0:
                predicted[candidate_iidx] = numerator / denominator

        top_indices = np.argsort(predicted)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if predicted[idx] == -np.inf:
                break
            results.append((rm.item_id_map[idx], float(predicted[idx])))

        return results

    @property
    def name(self) -> str:
        return f"ItemKNN(k={self.k}, sim={self.similarity_name})"
