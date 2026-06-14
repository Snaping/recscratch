"""
Demographic-based cold start recommender.

Groups users by demographic attributes (age, location, etc.) and
computes group-level item preferences for new users.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix


class DemographicRecommender(BaseRecommender):
    """Recommends items based on demographic group preferences.

    Groups users by demographic attributes and computes average item
    ratings per group. New users are assigned to the most similar
    demographic group.

    Args:
        age_bins: List of (min, max, label) tuples for age bucketing.
            Default: [(0, 18, '<18'), (18, 25, '18-25'), (25, 35, '25-35'),
                      (35, 50, '35-50'), (50, 200, '50+')]
        location_col: Column name for location in user demographics.
        age_col: Column name for age in user demographics.
        user_id_col: Column name for user ID in demographics DataFrame.
    """

    def __init__(
        self,
        age_bins: List[Tuple] = None,
        location_col: str = "Location",
        age_col: str = "Age",
        user_id_col: str = "User-ID",
    ):
        self.age_bins = age_bins or [
            (0, 18, "<18"),
            (18, 25, "18-25"),
            (25, 35, "25-35"),
            (35, 50, "35-50"),
            (50, 200, "50+"),
        ]
        self.location_col = location_col
        self.age_col = age_col
        self.user_id_col = user_id_col

        self._group_item_scores = {}  # group_key → {item_id: avg_score}
        self._user_to_group = {}
        self._global_popularity = []
        self._rating_matrix = None

    def _assign_age_group(self, age) -> str:
        """Map a numeric age to a bucket label."""
        if pd.isna(age):
            return "unknown"
        try:
            age = float(age)
        except (ValueError, TypeError):
            return "unknown"
        for low, high, label in self.age_bins:
            if low <= age < high:
                return label
        return "unknown"

    def _extract_location_region(self, location: str) -> str:
        """Extract country/region from a location string."""
        if not isinstance(location, str) or not location.strip():
            return "unknown"
        parts = [p.strip().lower() for p in location.split(",")]
        return parts[-1] if parts else "unknown"

    def fit(self, data, user_demographics: pd.DataFrame = None) -> None:
        """Build group-level item preferences.

        Args:
            data: RatingMatrix instance.
            user_demographics: DataFrame with user demographic info.
        """
        if isinstance(data, RatingMatrix):
            self._rating_matrix = data

        if user_demographics is None:
            raise ValueError("user_demographics DataFrame is required.")

        demo = user_demographics.copy()

        # Compute group assignments
        if self.age_col in demo.columns:
            demo["age_group"] = demo[self.age_col].apply(self._assign_age_group)
        else:
            demo["age_group"] = "unknown"

        if self.location_col in demo.columns:
            demo["region"] = demo[self.location_col].apply(self._extract_location_region)
        else:
            demo["region"] = "unknown"

        # Group key is (age_group, region)
        demo["group_key"] = demo["age_group"] + "|" + demo["region"]

        # Map user IDs to groups
        for _, row in demo.iterrows():
            uid = row[self.user_id_col]
            self._user_to_group[uid] = row["group_key"]

        # Compute group-level item scores
        if self._rating_matrix is not None:
            ratings_df = self._rating_matrix.df.copy()
            # Merge group info
            user_groups = pd.DataFrame(
                list(self._user_to_group.items()),
                columns=["userid", "group_key"]
            )
            merged = ratings_df.merge(user_groups, on="userid", how="left")
            merged = merged.dropna(subset=["group_key"])

            if len(merged) > 0:
                group_item = merged.groupby(["group_key", "itemid"])["rating"].agg(
                    ["mean", "count"]
                ).reset_index()

                for group_key in group_item["group_key"].unique():
                    group_data = group_item[group_item["group_key"] == group_key]
                    # Score = mean rating weighted by count
                    scores = {}
                    for _, row in group_data.iterrows():
                        # Weight by log(count) to favor items with more ratings
                        scores[row["itemid"]] = row["mean"] * np.log1p(row["count"])
                    self._group_item_scores[group_key] = scores

            # Global popularity fallback
            item_scores = ratings_df.groupby("itemid")["rating"].agg(["mean", "count"])
            item_scores["score"] = item_scores["mean"] * np.log1p(item_scores["count"])
            self._global_popularity = item_scores.sort_values(
                "score", ascending=False
            ).index.tolist()

    def predict(self, user_id, item_id) -> float:
        """Predict based on demographic group preference."""
        group = self._user_to_group.get(user_id)
        if group and group in self._group_item_scores:
            return self._group_item_scores[group].get(item_id, 0.0)
        return 0.0

    def recommend(
        self, user_id, top_k: int = 10, exclude_seen: bool = True
    ) -> List[Tuple]:
        """Recommend top items for user's demographic group."""
        rm = self._rating_matrix
        seen = set()
        if exclude_seen and rm and user_id in rm.user_to_idx:
            for item_id, _ in rm.get_user_items(user_id):
                seen.add(item_id)

        group = self._user_to_group.get(user_id)
        if group and group in self._group_item_scores:
            scores = self._group_item_scores[group]
            sorted_items = sorted(
                [(item, score) for item, score in scores.items() if item not in seen],
                key=lambda x: x[1],
                reverse=True,
            )
            return sorted_items[:top_k]

        # Fallback to global popularity
        results = []
        for item_id in self._global_popularity:
            if item_id not in seen:
                results.append((item_id, 1.0))
                if len(results) >= top_k:
                    break
        return results

    @property
    def name(self) -> str:
        return "DemographicRecommender"
