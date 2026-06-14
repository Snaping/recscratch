"""
Content-based recommendation using item metadata.

Refactored from the original content_based.py to use the BaseRecommender
interface while preserving NLP preprocessing and TF-IDF vectorization.
"""

import re
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class ContentBased(BaseRecommender):
    """Content-based recommender using TF-IDF text features.

    Uses item descriptions/metadata to compute item-item similarity via
    TF-IDF vectorization and cosine similarity.

    Args:
        text_col: Column name in the metadata DataFrame containing text descriptions.
        id_col: Column name containing item identifiers (matching RatingMatrix item IDs).
        use_linear_kernel: If True, use linear kernel instead of cosine similarity.
    """

    def __init__(
        self,
        text_col: str = "overview",
        id_col: str = "id",
        use_linear_kernel: bool = False,
    ):
        self.text_col = text_col
        self.id_col = id_col
        self.use_linear_kernel = use_linear_kernel

        self._sim_matrix = None
        self._item_to_sim_idx = {}  # item_id → index in similarity matrix
        self._sim_idx_to_item = {}
        self._rating_matrix = None
        self._tfidf = None

    @staticmethod
    def _preprocess_text(text: str) -> str:
        """Basic text preprocessing."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"\W+", " ", text)
        text = text.strip()
        return text

    def fit(self, data, item_metadata: Optional[pd.DataFrame] = None) -> None:
        """Fit the content-based model.

        Args:
            data: RatingMatrix instance (for recommend/predict interface).
            item_metadata: DataFrame with item metadata. Must contain at least
                the id_col and text_col columns.
        """
        if isinstance(data, RatingMatrix):
            self._rating_matrix = data

        if item_metadata is None:
            raise ValueError("item_metadata DataFrame is required for ContentBased.")

        metadata = item_metadata.copy()
        metadata[self.text_col] = metadata[self.text_col].fillna("").apply(
            self._preprocess_text
        )

        # Build TF-IDF features
        self._tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = self._tfidf.fit_transform(metadata[self.text_col])

        # Compute similarity matrix
        if self.use_linear_kernel:
            self._sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)
        else:
            self._sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

        # Build item ↔ index mappings
        for idx, item_id in enumerate(metadata[self.id_col]):
            self._item_to_sim_idx[item_id] = idx
            self._sim_idx_to_item[idx] = item_id

    def predict(self, user_id, item_id) -> float:
        """Predict rating based on content similarity to user's liked items."""
        rm = self._rating_matrix
        if rm is None or user_id not in rm.user_to_idx:
            return 0.0
        if item_id not in self._item_to_sim_idx:
            return 0.0

        # Get user's rated items and their ratings
        user_items = rm.get_user_items(user_id)
        if not user_items:
            return float(rm.df["rating"].mean())

        target_sim_idx = self._item_to_sim_idx[item_id]

        # Weighted average of ratings by content similarity
        numerator = 0.0
        denominator = 0.0
        for rated_item_id, rating in user_items:
            if rated_item_id not in self._item_to_sim_idx:
                continue
            rated_sim_idx = self._item_to_sim_idx[rated_item_id]
            sim = self._sim_matrix[target_sim_idx, rated_sim_idx]
            if sim > 0:
                numerator += sim * rating
                denominator += sim

        if denominator == 0:
            return float(rm.df["rating"].mean())
        return float(numerator / denominator)

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend items similar in content to user's highly-rated items."""
        rm = self._rating_matrix
        if rm is None or user_id not in rm.user_to_idx:
            return []

        user_items = rm.get_user_items(user_id)
        if not user_items:
            return []

        seen_ids = {item_id for item_id, _ in user_items} if exclude_seen else set()

        # Aggregate similarity scores weighted by user ratings
        scores = {}
        for target_idx in range(len(self._sim_idx_to_item)):
            target_item = self._sim_idx_to_item[target_idx]
            if target_item in seen_ids:
                continue

            weighted_sum = 0.0
            sim_sum = 0.0
            for rated_item_id, rating in user_items:
                if rated_item_id not in self._item_to_sim_idx:
                    continue
                rated_idx = self._item_to_sim_idx[rated_item_id]
                sim = self._sim_matrix[target_idx, rated_idx]
                if sim > 0:
                    weighted_sum += sim * rating
                    sim_sum += sim

            if sim_sum > 0:
                scores[target_item] = weighted_sum / sim_sum

        # Sort and return top-k
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_k]

    @property
    def name(self) -> str:
        return f"ContentBased(col={self.text_col})"
