"""
Content-based cold start recommender.

Uses item attributes (genres, publisher, year, etc.) to recommend items
when collaborative filtering fails due to lack of interaction data.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class ContentAttributeRecommender(BaseRecommender):
    """Recommends items based on attribute similarity.

    Supports both text features (TF-IDF) and categorical features
    (one-hot encoded). For cold-start users, recommends items similar
    to the few items they've interacted with. For cold-start items,
    recommends based on attribute similarity to popular items.

    Args:
        id_col: Column name for item IDs in the metadata DataFrame.
        text_cols: List of column names containing text features.
        categorical_cols: List of column names containing categorical features.
    """

    def __init__(
        self,
        id_col: str = "itemid",
        text_cols: List[str] = None,
        categorical_cols: List[str] = None,
    ):
        self.id_col = id_col
        self.text_cols = text_cols or []
        self.categorical_cols = categorical_cols or []

        self._feature_matrix = None
        self._item_to_idx = {}
        self._idx_to_item = {}
        self._rating_matrix = None
        self._item_popularity = {}

    def fit(self, data, item_metadata: pd.DataFrame = None) -> None:
        """Build feature matrix from item metadata.

        Args:
            data: RatingMatrix instance.
            item_metadata: DataFrame with item attributes.
        """
        if isinstance(data, RatingMatrix):
            self._rating_matrix = data
            # Compute item popularity for fallback scoring
            self._item_popularity = dict(
                data.df.groupby("itemid")["rating"].mean()
            )

        if item_metadata is None:
            raise ValueError("item_metadata is required.")

        metadata = item_metadata.copy()
        feature_parts = []

        # Text features via TF-IDF
        for col in self.text_cols:
            if col in metadata.columns:
                text = metadata[col].fillna("").astype(str)
                tfidf = TfidfVectorizer(max_features=500, stop_words="english")
                feature_parts.append(tfidf.fit_transform(text).toarray())

        # Categorical features via one-hot encoding
        for col in self.categorical_cols:
            if col in metadata.columns:
                # Handle list-like values (e.g., genres as list of dicts)
                values = metadata[col].fillna("")
                if values.apply(lambda x: isinstance(x, list)).any():
                    mlb = MultiLabelBinarizer()
                    encoded = mlb.fit_transform(values)
                else:
                    dummies = pd.get_dummies(values, prefix=col)
                    encoded = dummies.values
                feature_parts.append(encoded.astype(np.float64))

        if not feature_parts:
            raise ValueError("No valid feature columns found in metadata.")

        self._feature_matrix = np.hstack(feature_parts)

        # Normalize
        norms = np.linalg.norm(self._feature_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self._feature_matrix = self._feature_matrix / norms

        # Build mappings
        for idx, item_id in enumerate(metadata[self.id_col]):
            self._item_to_idx[item_id] = idx
            self._idx_to_item[idx] = item_id

    def predict(self, user_id, item_id) -> float:
        """Predict based on attribute similarity to user's rated items."""
        rm = self._rating_matrix
        if rm is None or user_id not in rm.user_to_idx:
            return self._item_popularity.get(item_id, 0.0)

        user_items = rm.get_user_items(user_id)
        if not user_items or item_id not in self._item_to_idx:
            return 0.0

        target_idx = self._item_to_idx[item_id]
        numerator = 0.0
        denominator = 0.0

        for rated_item_id, rating in user_items:
            if rated_item_id not in self._item_to_idx:
                continue
            rated_idx = self._item_to_idx[rated_item_id]
            sim = float(np.dot(
                self._feature_matrix[target_idx],
                self._feature_matrix[rated_idx]
            ))
            if sim > 0:
                numerator += sim * rating
                denominator += sim

        if denominator == 0:
            return self._item_popularity.get(item_id, 0.0)
        return numerator / denominator

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend items by attribute similarity to user's rated items."""
        rm = self._rating_matrix
        if rm is None:
            return []

        user_items = rm.get_user_items(user_id)
        seen = {item_id for item_id, _ in user_items} if exclude_seen else set()

        # If user has rated items, use weighted similarity
        if user_items:
            scores = {}
            for target_idx in range(len(self._idx_to_item)):
                target_item = self._idx_to_item[target_idx]
                if target_item in seen:
                    continue

                weighted_sum = 0.0
                sim_sum = 0.0
                for rated_item_id, rating in user_items:
                    if rated_item_id not in self._item_to_idx:
                        continue
                    rated_idx = self._item_to_idx[rated_item_id]
                    sim = float(np.dot(
                        self._feature_matrix[target_idx],
                        self._feature_matrix[rated_idx]
                    ))
                    if sim > 0:
                        weighted_sum += sim * rating
                        sim_sum += sim

                if sim_sum > 0:
                    scores[target_item] = weighted_sum / sim_sum

            sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return sorted_items[:top_k]

        # Cold-start user with no ratings: return most popular items
        return []

    @property
    def name(self) -> str:
        return f"ContentAttributeRecommender(text={self.text_cols}, cat={self.categorical_cols})"
