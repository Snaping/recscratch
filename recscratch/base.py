"""Common recommender interface.

Every model in the framework (the from-scratch :class:`MatrixFactorization`, the
adapters that wrap the legacy models, the hybrid combiners and the cold-start
recommender) implements :class:`BaseRecommender`. This single interface is what
makes the evaluation framework, hybrid strategies and cold-start fallback able to
treat any model interchangeably.

A subclass must implement :meth:`fit`, :meth:`predict` and :meth:`recommend`.
After ``fit`` it is expected to store the training data in ``self.rating_matrix_``
so the default :meth:`known_user`, :meth:`known_item` and :meth:`seen_items`
helpers work out of the box.
"""

from abc import ABC, abstractmethod


class BaseRecommender(ABC):
    """Abstract base class shared by all recommenders.

    Conventions
    -----------
    - ``recommend`` returns a list of ``(item_id, score)`` tuples sorted by
      descending score (best first).
    - ``predict`` returns a real-valued rating estimate on the *raw* rating
      scale (i.e. de-normalized) so it is directly comparable against held-out
      ratings for RMSE / MAE.
    - After ``fit`` the training :class:`~recscratch.rating_matrix.RatingMatrix`
      is available as ``self.rating_matrix_``.
    """

    #: set by ``fit`` in concrete subclasses
    rating_matrix_ = None

    @abstractmethod
    def fit(self, rating_matrix):
        """Train the model on a :class:`~recscratch.rating_matrix.RatingMatrix`.

        Returns ``self`` to allow ``model.fit(rm).recommend(...)`` chaining.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, user_id, item_id):
        """Return the estimated rating for ``(user_id, item_id)`` (raw scale)."""
        raise NotImplementedError

    @abstractmethod
    def recommend(self, user_id, k=10, exclude_seen=True):
        """Return the top-``k`` ``(item_id, score)`` recommendations for a user."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Convenience helpers (rely on ``self.rating_matrix_`` being set)
    # ------------------------------------------------------------------
    def known_user(self, user_id):
        """Whether ``user_id`` was seen during training."""
        rm = self.rating_matrix_
        return rm is not None and user_id in rm.user_index

    def known_item(self, item_id):
        """Whether ``item_id`` was seen during training."""
        rm = self.rating_matrix_
        return rm is not None and item_id in rm.item_index

    def seen_items(self, user_id):
        """Set of item ids the user already rated in the training data."""
        rm = self.rating_matrix_
        if rm is None or user_id not in rm.user_index:
            return set()
        return set(rm.user_history(user_id).keys())

    def recommend_for_users(self, user_ids, k=10, exclude_seen=True):
        """Convenience: ``{user_id: [(item_id, score), ...]}`` for many users."""
        return {u: self.recommend(u, k=k, exclude_seen=exclude_seen) for u in user_ids}
