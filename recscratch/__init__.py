"""recscratch: recommendation from scratch.

A small, dependency-light teaching framework for recommender systems. The
public API below is safe to import without optional dependencies such as
``nltk`` (the text/content model imports it lazily, only when actually used).

Typical use::

    from recscratch import RatingMatrix, MatrixFactorization, Evaluator

    rm = RatingMatrix(df, timestamp_col="timestamp")
    train, test = rm.split_temporal(test_size=0.2)
    model = MatrixFactorization(n_factors=50).fit(train)
    print(Evaluator(train, test).report(model))
"""

from recscratch.base import BaseRecommender
from recscratch.rating_matrix import RatingMatrix
from recscratch import similarity, metrics
from recscratch.similarity import (
    cosine_similarity_matrix,
    pearson_similarity_matrix,
    jaccard_similarity_matrix,
    get_similarity_matrix,
)
from recscratch.matrix_factorization import MatrixFactorization
from recscratch.adapters import (
    MeanRatingAdapter,
    MostPopAdapter,
    UserKNNAdapter,
    ItemKNNAdapter,
    ContentBasedAdapter,
)
from recscratch.evaluator import Evaluator
from recscratch.hybrid import WeightedHybrid, SwitchingHybrid, BordaCountHybrid
from recscratch.coldstart import (
    ItemContentColdStart,
    DemographicColdStart,
    ColdStartRecommender,
)

__version__ = "0.2.0"

__all__ = [
    "BaseRecommender",
    "RatingMatrix",
    "similarity",
    "metrics",
    "cosine_similarity_matrix",
    "pearson_similarity_matrix",
    "jaccard_similarity_matrix",
    "get_similarity_matrix",
    "MatrixFactorization",
    "MeanRatingAdapter",
    "MostPopAdapter",
    "UserKNNAdapter",
    "ItemKNNAdapter",
    "ContentBasedAdapter",
    "Evaluator",
    "WeightedHybrid",
    "SwitchingHybrid",
    "BordaCountHybrid",
    "ItemContentColdStart",
    "DemographicColdStart",
    "ColdStartRecommender",
]
