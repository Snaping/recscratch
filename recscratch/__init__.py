"""
recscratch: Recommendation system algorithms from scratch.

An extensible teaching framework for recommendation systems, implementing
collaborative filtering, content-based, matrix factorization, hybrid
strategies, and cold-start solutions.
"""

from recscratch.data.rating_matrix import RatingMatrix
from recscratch.data import similarity

from recscratch.models.base import BaseRecommender
from recscratch.models.user_knn import UserKNN
from recscratch.models.item_knn import ItemKNN
from recscratch.models.content_based import ContentBased
from recscratch.models.non_personalized import MeanRating, MostPop
from recscratch.models.svd import SVD

from recscratch.evaluation.evaluator import Evaluator
from recscratch.evaluation import metrics
from recscratch.evaluation import visualization

from recscratch.hybrid.strategies import WeightedHybrid, SwitchingHybrid, BordaCountHybrid

from recscratch.cold_start.content_recommender import ContentAttributeRecommender
from recscratch.cold_start.demographic import DemographicRecommender
from recscratch.cold_start.adapter import ColdStartAdapter

__version__ = "2.0.0"
