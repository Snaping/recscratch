"""Data abstraction layer: RatingMatrix and similarity computations."""

from recscratch.data.rating_matrix import RatingMatrix
from recscratch.data.similarity import (
    cosine_similarity,
    pearson_correlation,
    jaccard_similarity,
    adjusted_cosine_similarity,
    SIMILARITY_FUNCTIONS,
)
