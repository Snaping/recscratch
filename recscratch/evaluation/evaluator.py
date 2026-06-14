"""
Unified evaluator for recommendation models.

One call generates a complete evaluation report across multiple models
and metrics (both rating prediction and ranking).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from tqdm import tqdm

from recscratch.models.base import BaseRecommender
from recscratch.data.rating_matrix import RatingMatrix
from recscratch.evaluation.metrics import (
    rmse, mae, evaluate_ranking_for_users, coverage
)


class Evaluator:
    """Unified evaluation interface for recommendation models.

    Args:
        models: Dict mapping model name → fitted BaseRecommender instance.
        train_data: Training RatingMatrix (for computing seen items, coverage).
        test_data: Test RatingMatrix (ground truth for evaluation).
    """

    def __init__(
        self,
        models: Dict[str, BaseRecommender],
        train_data: RatingMatrix,
        test_data: RatingMatrix,
    ):
        self.models = models
        self.train_data = train_data
        self.test_data = test_data

    def evaluate_rating_prediction(self) -> pd.DataFrame:
        """Evaluate RMSE and MAE for rating prediction on test data.

        Returns:
            DataFrame with columns [Model, RMSE, MAE].
        """
        results = []
        test_pairs = list(zip(
            self.test_data.df["userid"].values,
            self.test_data.df["itemid"].values,
        ))
        test_ratings = self.test_data.df["rating"].values

        for name, model in self.models.items():
            predictions = model.predict_batch(test_pairs)
            results.append({
                "Model": name,
                "RMSE": rmse(test_ratings, predictions),
                "MAE": mae(test_ratings, predictions),
            })

        return pd.DataFrame(results)

    def evaluate_ranking(
        self, k_values: List[int] = None, top_n: int = 50
    ) -> pd.DataFrame:
        """Evaluate ranking metrics for all models.

        Args:
            k_values: List of k values for @k metrics.
            top_n: Number of items to generate per user for ranking evaluation.

        Returns:
            DataFrame with columns [Model, metric_name, value].
        """
        if k_values is None:
            k_values = [5, 10, 20]

        # Build ground truth: for each user, items in test set
        user_ground_truth = {}
        for _, row in self.test_data.df.iterrows():
            uid = row["userid"]
            iid = row["itemid"]
            if uid not in user_ground_truth:
                user_ground_truth[uid] = []
            user_ground_truth[uid].append(iid)

        all_results = []

        for name, model in self.models.items():
            user_recommendations = {}
            all_recommended = set()

            # Generate recommendations for each test user
            for user_id in tqdm(user_ground_truth.keys(), desc=f"Recs ({name})"):
                recs = model.recommend(user_id, top_k=top_n, exclude_seen=True)
                user_recommendations[user_id] = recs
                for item_id, _ in recs:
                    all_recommended.add(item_id)

            # Compute metrics
            metrics = evaluate_ranking_for_users(
                user_ground_truth, user_recommendations, k_values
            )

            # Add coverage
            metrics["Coverage"] = coverage(
                all_recommended, self.train_data.n_items
            )

            for metric_name, value in metrics.items():
                all_results.append({
                    "Model": name,
                    "Metric": metric_name,
                    "Value": value,
                })

        return pd.DataFrame(all_results)

    def full_report(
        self, k_values: List[int] = None, top_n: int = 50
    ) -> Dict[str, pd.DataFrame]:
        """Generate a complete evaluation report.

        Args:
            k_values: List of k values for ranking metrics.
            top_n: Number of items per user for ranking.

        Returns:
            Dict with keys 'rating_prediction' and 'ranking', each a DataFrame.
            Also prints formatted tables.
        """
        print("\n" + "=" * 60)
        print("  RECOMMENDATION SYSTEM EVALUATION REPORT")
        print("=" * 60)

        # Rating prediction
        print("\n--- Rating Prediction ---")
        rating_results = self.evaluate_rating_prediction()
        print(rating_results.to_string(index=False))

        # Ranking
        print("\n--- Ranking Metrics ---")
        ranking_results = self.evaluate_ranking(k_values, top_n)

        # Pivot for display: rows = Model, columns = Metric
        pivot = ranking_results.pivot_table(
            index="Model", columns="Metric", values="Value"
        )
        print(pivot.to_string())

        print("\n" + "=" * 60)

        return {
            "rating_prediction": rating_results,
            "ranking": ranking_results,
        }
