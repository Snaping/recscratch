"""Recommendation models: collaborative filtering, content-based, baselines."""

from recscratch.models.base import BaseRecommender
from recscratch.models.user_knn import UserKNN
from recscratch.models.item_knn import ItemKNN
from recscratch.models.content_based import ContentBased
from recscratch.models.non_personalized import MeanRating, MostPop
from recscratch.models.svd import SVD
