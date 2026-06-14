"""
recscratch v2.0 — Full pipeline demonstration.

This example showcases the refactored recommendation system framework:
1. Data loading and RatingMatrix construction
2. Train/test splitting (random, leave-one-out, temporal)
3. Model training (UserKNN, ItemKNN, SVD, MostPop, MeanRating)
4. Unified evaluation with full report
5. Hybrid recommendation strategies
6. Cold-start adapter with automatic fallback
7. Visualization of results
"""

from recscratch.data.rating_matrix import RatingMatrix
from recscratch.data import similarity

from recscratch.models.user_knn import UserKNN
from recscratch.models.item_knn import ItemKNN
from recscratch.models.non_personalized import MeanRating, MostPop
from recscratch.models.svd import SVD
from recscratch.models.content_based import ContentBased

from recscratch.evaluation.evaluator import Evaluator
from recscratch.evaluation.visualization import (
    plot_metrics_vs_k,
    plot_model_comparison_bar,
)

from recscratch.hybrid.strategies import WeightedHybrid, BordaCountHybrid, SwitchingHybrid

from recscratch.cold_start.content_recommender import ContentAttributeRecommender
from recscratch.cold_start.demographic import DemographicRecommender
from recscratch.cold_start.adapter import ColdStartAdapter

from recscratch.utils.processing import load_movielens

import pandas as pd


def main():
    print("=" * 70)
    print("  recscratch v2.0 — Recommendation System Framework Demo")
    print("=" * 70)

    # ============================================================= #
    #  1. DATA LOADING & RATING MATRIX
    # ============================================================= #
    print("\n[1] Loading MovieLens dataset...")
    data = load_movielens("data_example/Movielens/ml-latest-small")
    ratings_df = data["ratings"]
    print(f"    Loaded {len(ratings_df):,} ratings")

    # Build RatingMatrix
    rm = RatingMatrix(
        ratings_df,
        user_col="userid",
        item_col="itemid",
        rating_col="rating",
        timestamp_col="timestamp",
    )
    rm.print_stats()

    # ============================================================= #
    #  2. TRAIN/TEST SPLITTING
    # ============================================================= #
    print("\n[2] Splitting data...")

    # Random split (80/20)
    train_rm, test_rm = rm.split_random(test_ratio=0.2, seed=42)
    print(f"    Random split:   train={len(train_rm.df):,}, test={len(test_rm.df):,}")

    # Leave-one-out split
    train_loo, test_loo = rm.split_leave_one_out()
    print(f"    Leave-one-out:  train={len(train_loo.df):,}, test={len(test_loo.df):,}")

    # Temporal split
    train_temp, test_temp = rm.split_temporal(test_ratio=0.2)
    print(f"    Temporal split: train={len(train_temp.df):,}, test={len(test_temp.df):,}")

    # Use random split for the rest of the demo
    train, test = train_rm, test_rm

    # Normalization demo
    train_normalized = train.normalize(method="user_mean")
    print(f"    User-mean normalized: rating range "
          f"[{train_normalized.df['rating'].min():.2f}, "
          f"{train_normalized.df['rating'].max():.2f}]")

    # ============================================================= #
    #  3. SIMILARITY COMPUTATION
    # ============================================================= #
    print("\n[3] Computing similarity matrices (small subset for speed)...")
    # Use a small subset for demonstration
    small_df = train.df.head(2000)
    small_rm = RatingMatrix(small_df, "userid", "itemid", "rating")

    cos_sim = similarity.cosine_similarity(small_rm.sparse_matrix, axis="user")
    print(f"    Cosine similarity matrix shape: {cos_sim.shape}")

    jac_sim = similarity.jaccard_similarity(small_rm.sparse_matrix, axis="user")
    print(f"    Jaccard similarity matrix shape: {jac_sim.shape}")

    # ============================================================= #
    #  4. MODEL TRAINING
    # ============================================================= #
    print("\n[4] Training models...")

    # Use a manageable subset for training (speed)
    train_subset_df = train.df.sample(n=min(10000, len(train.df)), random_state=42)
    train_sub = RatingMatrix(train_subset_df, "userid", "itemid", "rating")

    # Test on a subset too
    test_subset_df = test.df.sample(n=min(2000, len(test.df)), random_state=42)
    test_sub = RatingMatrix(test_subset_df, "userid", "itemid", "rating")

    # UserKNN
    print("    Training UserKNN (k=20, cosine)...")
    user_knn = UserKNN(k=20, similarity="cosine")
    user_knn.fit(train_sub)

    # ItemKNN
    print("    Training ItemKNN (k=20, cosine)...")
    item_knn = ItemKNN(k=20, similarity="cosine")
    item_knn.fit(train_sub)

    # SVD
    print("    Training SVD (50 factors, 10 epochs)...")
    svd = SVD(n_factors=50, n_epochs=10, learning_rate=0.005, reg_lambda=0.02)
    svd.fit(train_sub)

    # Baselines
    print("    Training MeanRating and MostPop baselines...")
    mean_rating = MeanRating()
    mean_rating.fit(train_sub)

    most_pop = MostPop()
    most_pop.fit(train_sub)

    models = {
        "UserKNN": user_knn,
        "ItemKNN": item_knn,
        "SVD": svd,
        "MeanRating": mean_rating,
        "MostPop": most_pop,
    }

    # ============================================================= #
    #  5. UNIFIED EVALUATION
    # ============================================================= #
    print("\n[5] Running unified evaluation...")

    evaluator = Evaluator(models, train_data=train_sub, test_data=test_sub)
    report = evaluator.full_report(k_values=[5, 10, 20], top_n=50)

    # ============================================================= #
    #  6. VISUALIZATION
    # ============================================================= #
    print("\n[6] Generating visualizations...")

    plot_model_comparison_bar(
        report["rating_prediction"],
        save_path="model_comparison_rating.png"
    )

    plot_metrics_vs_k(
        report["ranking"],
        metrics=["Precision", "Recall", "NDCG"],
        save_path="metrics_vs_k.png"
    )

    # ============================================================= #
    #  7. HYBRID STRATEGIES
    # ============================================================= #
    print("\n[7] Demonstrating hybrid strategies...")

    # Weighted hybrid
    weighted = WeightedHybrid(
        models=[user_knn, svd, most_pop],
        weights=[0.4, 0.4, 0.2],
    )
    weighted.fit(train_sub)
    sample_user = test_sub.df["userid"].iloc[0]
    recs = weighted.recommend(sample_user, top_k=5)
    print(f"    WeightedHybrid recommendations for user {sample_user}:")
    for item, score in recs:
        print(f"      Item {item}: score={score:.4f}")

    # Borda Count hybrid
    borda = BordaCountHybrid(models=[user_knn, svd, most_pop])
    borda.fit(train_sub)
    recs = borda.recommend(sample_user, top_k=5)
    print(f"\n    BordaCountHybrid recommendations for user {sample_user}:")
    for item, score in recs:
        print(f"      Item {item}: score={score:.2f}")

    # Switching hybrid (use SVD for active users, MostPop for inactive)
    def user_selector(user_id, context):
        if context.get("n_ratings", 0) >= 10:
            return "SVD"
        return "MostPop"

    switching = SwitchingHybrid(
        models={"SVD": svd, "MostPop": most_pop},
        selector_fn=user_selector,
    )
    switching.fit(train_sub)
    recs = switching.recommend(sample_user, top_k=5)
    print(f"\n    SwitchingHybrid recommendations for user {sample_user}:")
    for item, score in recs:
        print(f"      Item {item}: score={score:.4f}")

    # ============================================================= #
    #  8. COLD START SOLUTIONS
    # ============================================================= #
    print("\n[8] Demonstrating cold-start solutions...")

    # Content attribute recommender (using movie genres)
    movies = data["movies"]
    if movies is not None and "genres" in movies.columns:
        print("    Training ContentAttributeRecommender...")
        content_rec = ContentAttributeRecommender(
            id_col="id",
            text_cols=["overview"],
            categorical_cols=["genres"],
        )
        content_rec.fit(train_sub, item_metadata=movies)

        # Cold-start adapter: UserKNN primary, content fallback
        adapter = ColdStartAdapter(
            primary_model=user_knn,
            fallback_model=content_rec,
            min_ratings=5,
        )
        adapter.fit(train_sub)

        # Test on a cold-start user (few ratings)
        cold_users = test_sub.df.groupby("userid").size()
        cold_user_id = cold_users.idxmin()

        recs = adapter.recommend(cold_user_id, top_k=5)
        print(f"    ColdStartAdapter for cold user {cold_user_id}:")
        for item, score in recs:
            print(f"      Item {item}: score={score:.4f}")
        print(f"    Fallback rate: {adapter.fallback_rate:.1%}")

    # Demographic recommender (would use Book dataset's Users.csv)
    print("\n    DemographicRecommender requires user demographic data.")
    print("    (See Book dataset example in documentation)")

    # ============================================================= #
    #  DONE
    # ============================================================= #
    print("\n" + "=" * 70)
    print("  Demo complete! Check generated PNG files for visualizations.")
    print("=" * 70)


if __name__ == "__main__":
    main()
