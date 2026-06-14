"""
SVD Matrix Factorization for recommendation.

Implements basic Singular Value Decomposition via Stochastic Gradient Descent,
learning latent user and item factor vectors.
"""

import numpy as np
from typing import List, Tuple

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class SVD(BaseRecommender):
    """Matrix factorization via SGD.

    Decomposes the rating matrix R ≈ P @ Q^T + b_u + b_i + global_mean,
    where P is the user factor matrix and Q is the item factor matrix.

    Args:
        n_factors: Number of latent factors.
        learning_rate: SGD learning rate.
        reg_lambda: L2 regularization coefficient.
        n_epochs: Number of training epochs.
        bias: Whether to use user/item biases.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        n_factors: int = 50,
        learning_rate: float = 0.005,
        reg_lambda: float = 0.02,
        n_epochs: int = 20,
        bias: bool = True,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.lr = learning_rate
        self.reg_lambda = reg_lambda
        self.n_epochs = n_epochs
        self.use_bias = bias
        self.seed = seed

        self._P = None  # user factors
        self._Q = None  # item factors
        self._bu = None  # user biases
        self._bi = None  # item biases
        self._global_mean = 0.0
        self._rating_matrix = None
        self._train_losses = []

    def fit(self, data: RatingMatrix) -> None:
        """Train SVD model using SGD on observed ratings."""
        self._rating_matrix = data
        rng = np.random.RandomState(self.seed)

        n_users = data.n_users
        n_items = data.n_items

        # Initialize factors
        self._P = rng.normal(0, 0.1, (n_users, self.n_factors))
        self._Q = rng.normal(0, 0.1, (n_items, self.n_factors))
        self._bu = np.zeros(n_users)
        self._bi = np.zeros(n_items)
        self._global_mean = float(data.df["rating"].mean())

        # Extract training triples
        user_indices = data.df["userid"].map(data.user_to_idx).values
        item_indices = data.df["itemid"].map(data.item_to_idx).values
        ratings = data.df["rating"].values.astype(np.float64)

        self._train_losses = []

        for epoch in range(self.n_epochs):
            # Shuffle training data
            perm = rng.permutation(len(ratings))
            total_loss = 0.0

            for idx in perm:
                u = user_indices[idx]
                i = item_indices[idx]
                r = ratings[idx]

                # Prediction
                pred = self._global_mean + self._bu[u] + self._bi[i]
                pred += np.dot(self._P[u], self._Q[i])

                err = r - pred
                total_loss += err ** 2

                # Update biases
                if self.use_bias:
                    self._bu[u] += self.lr * (err - self.reg_lambda * self._bu[u])
                    self._bi[i] += self.lr * (err - self.reg_lambda * self._bi[i])

                # Update factors
                p_u = self._P[u].copy()
                self._P[u] += self.lr * (err * self._Q[i] - self.reg_lambda * self._P[u])
                self._Q[i] += self.lr * (err * p_u - self.reg_lambda * self._Q[i])

            avg_loss = total_loss / len(ratings)
            self._train_losses.append(avg_loss)

    def predict(self, user_id, item_id) -> float:
        """Predict rating for a user-item pair."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx or item_id not in rm.item_to_idx:
            return self._global_mean

        uidx = rm.user_to_idx[user_id]
        iidx = rm.item_to_idx[item_id]

        pred = self._global_mean + self._bu[uidx] + self._bi[iidx]
        pred += np.dot(self._P[uidx], self._Q[iidx])
        return float(pred)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend top-k items for a user."""
        rm = self._rating_matrix
        if user_id not in rm.user_to_idx:
            return []

        uidx = rm.user_to_idx[user_id]

        # Compute scores for all items
        scores = self._global_mean + self._bu[uidx] + self._bi + self._P[uidx] @ self._Q.T

        if exclude_seen:
            user_row = rm.sparse_matrix[uidx].toarray().flatten()
            seen_items = np.where(user_row != 0)[0]
            scores[seen_items] = -np.inf

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] == -np.inf:
                break
            results.append((rm.item_id_map[idx], float(scores[idx])))

        return results

    @property
    def name(self) -> str:
        return f"SVD(factors={self.n_factors}, epochs={self.n_epochs})"
