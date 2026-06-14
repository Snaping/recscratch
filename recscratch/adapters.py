"""Adapters exposing the legacy models through :class:`BaseRecommender`.

The original model classes (``MeanRating``, ``MostPop``, ``ContentBased``,
``UserKNN``, ``ItemKNN``) are kept **unchanged**; these adapters wrap them so the
evaluation framework, hybrid combiners and cold-start fallback can treat every
model through one uniform ``fit`` / ``predict`` / ``recommend`` API.

Notes
-----
* ``UserKNNAdapter`` faithfully wraps the legacy :class:`UserKNN`. That class is
  O(n^2) in the number of users, so it is best used on modest data (or a
  subsample); predictions are cached per user to avoid recomputation.
* The legacy :class:`ItemKNN`'s public method returns *users for an item* rather
  than *items for a user*, so it cannot be wrapped as a user recommender.
  ``ItemKNNAdapter`` therefore implements standard item-based CF on the fast
  sparse :mod:`~recscratch.similarity` layer (the legacy class remains available
  for its own use case).
* ``ContentBasedAdapter`` wraps the legacy :class:`ContentBased` TF-IDF text
  model; it imports ``nltk`` lazily so the rest of the package works without it.
"""

import numpy as np

from recscratch.base import BaseRecommender
from recscratch import similarity as _sim
from recscratch.non_personalized import MeanRating, MostPop
from recscratch.memory_based import UserKNN


class MeanRatingAdapter(BaseRecommender):
    """User-average rating baseline (wraps :class:`MeanRating`).

    ``predict`` returns the user's mean rating (the model's defining behaviour).
    Since the mean model cannot rank items for a user, ``recommend`` returns the
    unseen items ordered by their global mean rating.
    """

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        df = rating_matrix.to_dataframe()
        self._mr = MeanRating()
        means = self._mr.avg_calculate(df)
        self.user_mean_ = dict(zip(means["userid"], means["AvgRating"]))
        self.global_mean_ = float(df["rating"].mean())
        item_means = df.groupby("itemid")["rating"].mean()
        self.item_mean_ = item_means.to_dict()
        # unseen-item ranking order (best mean rating first)
        self._ranked_items = list(item_means.sort_values(ascending=False).index)
        return self

    def predict(self, user_id, item_id):
        return float(self.user_mean_.get(user_id, self.global_mean_))

    def recommend(self, user_id, k=10, exclude_seen=True):
        seen = self.seen_items(user_id) if exclude_seen else set()
        out = []
        for it in self._ranked_items:
            if it in seen:
                continue
            out.append((it, float(self.item_mean_[it])))
            if len(out) >= k:
                break
        return out


class MostPopAdapter(BaseRecommender):
    """Most-popular baseline (wraps :class:`MostPop`).

    ``recommend`` returns unseen items ordered by training popularity (its
    strength); ``predict`` returns the item's mean rating so the model still has a
    defined rating estimate for RMSE/MAE.
    """

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        df = rating_matrix.to_dataframe()
        self._mp = MostPop()
        counts = self._mp.item_count(df)  # columns: itemid, Count
        self.popularity_ = dict(zip(counts["itemid"], counts["Count"]))
        self._ranked_items = list(counts.sort_values("Count", ascending=False)["itemid"])
        self.item_mean_ = df.groupby("itemid")["rating"].mean().to_dict()
        self.global_mean_ = float(df["rating"].mean())
        return self

    def predict(self, user_id, item_id):
        return float(self.item_mean_.get(item_id, self.global_mean_))

    def recommend(self, user_id, k=10, exclude_seen=True):
        seen = self.seen_items(user_id) if exclude_seen else set()
        out = []
        for it in self._ranked_items:
            if it in seen:
                continue
            out.append((it, float(self.popularity_[it])))
            if len(out) >= k:
                break
        return out


class UserKNNAdapter(BaseRecommender):
    """Faithful wrapper of the legacy user-based CF :class:`UserKNN`.

    Parameters
    ----------
    k_neighbors : int
        Number of nearest users the legacy model aggregates over.
    sim_name : {'cosine', 'pearson'}
        Similarity used by the legacy model.
    """

    def __init__(self, k_neighbors=40, sim_name="cosine"):
        self.k_neighbors = k_neighbors
        self.sim_name = sim_name

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        df = rating_matrix.to_dataframe()
        self._knn = UserKNN(df)
        self.user_mean_ = df.groupby("userid")["rating"].mean().to_dict()
        self.global_mean_ = float(df["rating"].mean())
        self._cache = {}
        return self

    def _ranked(self, user_id):
        if user_id not in self._cache:
            ranked = self._knn.get_recommendations(
                user_id, self.k_neighbors, self.sim_name, topK=None
            )
            # legacy returns [(rating, itemid)] -> {itemid: rating}
            self._cache[user_id] = {iid: r for r, iid in ranked}
        return self._cache[user_id]

    def predict(self, user_id, item_id):
        if not self.known_user(user_id):
            return float(self.global_mean_)
        score = self._ranked(user_id).get(item_id)
        if score is None:
            return float(self.user_mean_.get(user_id, self.global_mean_))
        return float(score)

    def recommend(self, user_id, k=10, exclude_seen=True):
        if not self.known_user(user_id):
            return []
        ranked = self._ranked(user_id)
        # The legacy UserKNN has a known variable-shadowing bug that can let a
        # user's already-seen items leak into its output, so we re-apply the
        # seen-item filter here defensively rather than modifying that class.
        seen = self.seen_items(user_id) if exclude_seen else set()
        items = [(iid, score) for iid, score in ranked.items() if iid not in seen]
        items.sort(key=lambda kv: kv[1], reverse=True)
        return [(iid, float(score)) for iid, score in items[:k]]


class ItemKNNAdapter(BaseRecommender):
    """Item-based collaborative filtering on the sparse similarity layer.

    Predicted score for ``(user, item)`` is the similarity-weighted average of the
    user's own ratings on neighbouring items::

        score(u, i) = sum_j sim(i, j) * r_uj / sum_j |sim(i, j)|

    where ``j`` ranges over items the user has rated. Uses
    :mod:`recscratch.similarity` (cosine / pearson / jaccard).

    Note
    ----
    A dense ``n_items x n_items`` similarity matrix is built at ``fit`` time, so
    very large catalogues should be subsampled.
    """

    def __init__(self, sim_name="cosine"):
        self.sim_name = sim_name

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        self.sim_ = _sim.get_similarity_matrix(
            self.sim_name, rating_matrix.matrix, axis="item"
        )
        self.abs_sim_ = np.abs(self.sim_)
        self.global_mean_ = (
            float(rating_matrix.matrix.data.mean())
            if rating_matrix.n_ratings
            else 0.0
        )
        return self

    def _user_scores(self, u_idx):
        """Predicted score for every item for internal user index ``u_idx``."""
        r = self.rating_matrix_.matrix.getrow(u_idx).toarray().ravel()
        mask = (r != 0).astype(float)
        numer = self.sim_ @ r
        denom = self.abs_sim_ @ mask
        scores = np.divide(
            numer, denom, out=np.zeros_like(numer), where=denom > 0
        )
        return scores

    def predict(self, user_id, item_id):
        rm = self.rating_matrix_
        if user_id not in rm.user_index or item_id not in rm.item_index:
            return float(self.global_mean_)
        u = rm.user_index[user_id]
        i = rm.item_index[item_id]
        scores = self._user_scores(u)
        val = scores[i]
        return float(val) if val != 0 else float(self.global_mean_)

    def recommend(self, user_id, k=10, exclude_seen=True):
        rm = self.rating_matrix_
        if user_id not in rm.user_index:
            return []
        u = rm.user_index[user_id]
        scores = self._user_scores(u).copy()
        if exclude_seen:
            scores[rm.matrix.getrow(u).indices] = -np.inf
        valid = np.isfinite(scores) & (scores > 0)
        n = int(valid.sum())
        if n == 0:
            return []
        k = min(k, n)
        order = np.argsort(-scores)[:k]
        return [(rm.item_ids[i], float(scores[i])) for i in order if scores[i] > 0]


class ContentBasedAdapter(BaseRecommender):
    """Content-based user recommender wrapping the legacy :class:`ContentBased`.

    Builds a TF-IDF item-item similarity matrix from a text column, then scores
    candidate items for a user by their average content similarity to the items
    the user already liked (rating >= ``like_threshold``).

    Parameters
    ----------
    content_df : pandas.DataFrame
        Item metadata; must contain ``id_col`` (matching the rating item ids) and
        ``text_col`` (free text such as a movie overview).
    id_col, text_col : str
        Column names in ``content_df``.
    like_threshold : float
        Minimum rating for an item to count as "liked" when profiling a user.

    Note
    ----
    Importing/using this adapter requires ``nltk`` (with the ``stopwords`` and
    ``punkt`` corpora), which the legacy text model depends on.
    """

    def __init__(self, content_df, id_col, text_col, like_threshold=4.0):
        self.content_df = content_df.reset_index(drop=True)
        self.id_col = id_col
        self.text_col = text_col
        self.like_threshold = like_threshold

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        # lazy import so the package does not require nltk unless this is used
        from recscratch.content_based import ContentBased

        cb = ContentBased()
        processed = cb.processing_on_list(list(self.content_df[self.text_col]))
        tfidf = cb.fit_tfidf(processed)
        self.sim_ = cb.fit_similarity_all_data(tfidf)
        ids = list(self.content_df[self.id_col])
        self.item_to_row_ = {iid: row for row, iid in enumerate(ids)}
        self.row_to_item_ = ids
        self.global_mean_ = (
            float(rating_matrix.matrix.data.mean())
            if rating_matrix.n_ratings
            else 0.0
        )
        return self

    def _liked_rows(self, user_id):
        rows = []
        for iid, rating in self.rating_matrix_.user_history(user_id).items():
            if rating >= self.like_threshold and iid in self.item_to_row_:
                rows.append(self.item_to_row_[iid])
        return rows

    def predict(self, user_id, item_id):
        if item_id not in self.item_to_row_:
            return float(self.global_mean_)
        liked = self._liked_rows(user_id)
        if not liked:
            return float(self.global_mean_)
        i = self.item_to_row_[item_id]
        sim = float(np.mean([self.sim_[i, j] for j in liked]))
        # map similarity in [0, 1] onto a rating offset around the mean
        return float(self.global_mean_ + sim)

    def recommend(self, user_id, k=10, exclude_seen=True):
        liked = self._liked_rows(user_id)
        if not liked:
            return []
        profile = self.sim_[liked].mean(axis=0)  # avg similarity to liked items
        seen = self.seen_items(user_id) if exclude_seen else set()
        scored = []
        for row, score in enumerate(profile):
            iid = self.row_to_item_[row]
            if iid in seen:
                continue
            scored.append((iid, float(score)))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:k]
