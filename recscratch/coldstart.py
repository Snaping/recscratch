"""Cold-start recommendation strategies (Req 4).

The cold-start problem is making recommendations when the collaborative signal is
missing: a **new item** has no ratings yet, and a **new user** has no history.
This module provides one strategy for each case plus a router that falls back
gracefully so a recommendation list is *always* produced:

* :class:`ItemContentColdStart` - handles **new items** using item content/
  metadata. It builds an item-feature matrix (multi-hot for list-valued columns
  such as MovieLens genres, one-hot for categorical columns such as a book's
  author/publisher, and optionally TF-IDF of a free-text column) and scores a
  candidate item for a user by its content similarity to the items that user has
  already liked.
* :class:`DemographicColdStart` - handles **new users** using demographics. It
  assigns every user to a segment (age bucket x country parsed from a location
  string) and recommends the most popular training items within the user's
  segment. Because the segment comes from the user table, it works even for a
  user with zero ratings.
* :class:`ColdStartRecommender` - the unified router. Known users with history
  are served by a ``primary`` collaborative model; brand-new users fall through
  to the demographic strategy; brand-new items are surfaced via the content
  strategy; and a final popularity ``fallback`` guarantees the returned list is
  never empty.
"""

import numpy as np
import pandas as pd

from recscratch.base import BaseRecommender
from recscratch.adapters import MostPopAdapter


class ItemContentColdStart(BaseRecommender):
    """Content-based scoring that can rank items with no ratings (new items).

    Parameters
    ----------
    item_features_df : pandas.DataFrame
        Item metadata; must contain ``id_col`` (matching the rating item ids).
    id_col : str
        Column holding the item id.
    categorical_cols : list of str, optional
        Single-valued categorical columns to one-hot encode (e.g. ``Book-Author``,
        ``Publisher``, ``Year-Of-Publication``).
    multi_label_cols : list of str, optional
        List-valued columns to multi-hot encode after splitting on ``sep`` (e.g.
        MovieLens pipe-separated ``genres``).
    text_col : str, optional
        Free-text column; if given it is TF-IDF encoded via the legacy
        :class:`~recscratch.content_based.ContentBased` (requires ``nltk``).
    sep : str
        Separator used to split ``multi_label_cols`` values.
    like_threshold : float
        Minimum rating for an item to count as "liked" when profiling a user.
    """

    def __init__(
        self,
        item_features_df,
        id_col,
        categorical_cols=None,
        multi_label_cols=None,
        text_col=None,
        sep="|",
        like_threshold=4.0,
    ):
        self.item_features_df = item_features_df.reset_index(drop=True)
        self.id_col = id_col
        self.categorical_cols = list(categorical_cols or [])
        self.multi_label_cols = list(multi_label_cols or [])
        self.text_col = text_col
        self.sep = sep
        self.like_threshold = like_threshold
        if not (self.categorical_cols or self.multi_label_cols or self.text_col):
            raise ValueError(
                "provide at least one of categorical_cols, multi_label_cols "
                "or text_col to build item features"
            )

    # ------------------------------------------------------------------
    # feature construction
    # ------------------------------------------------------------------
    def _multi_hot(self, series):
        rows = []
        vocab = {}
        for val in series:
            tokens = set()
            if isinstance(val, str):
                for tok in val.split(self.sep):
                    tok = tok.strip()
                    if tok:
                        tokens.add(tok)
                        vocab.setdefault(tok, len(vocab))
            rows.append(tokens)
        mat = np.zeros((len(rows), len(vocab)), dtype=float)
        for r, tokens in enumerate(rows):
            for tok in tokens:
                mat[r, vocab[tok]] = 1.0
        return mat

    def _build_feature_matrix(self):
        blocks = []
        for col in self.multi_label_cols:
            blocks.append(self._multi_hot(self.item_features_df[col]))
        for col in self.categorical_cols:
            dummies = pd.get_dummies(self.item_features_df[col].astype(str))
            blocks.append(dummies.to_numpy(dtype=float))
        if self.text_col is not None:
            # lazy import: only this branch needs nltk
            from recscratch.content_based import ContentBased

            cb = ContentBased()
            processed = cb.processing_on_list(
                list(self.item_features_df[self.text_col])
            )
            tfidf = cb.fit_tfidf(processed)
            blocks.append(np.asarray(tfidf, dtype=float))
        feats = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
        return feats

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        feats = self._build_feature_matrix()
        # L2-normalize rows so a dot product equals cosine similarity
        norms = np.sqrt((feats ** 2).sum(axis=1))
        inv = np.divide(
            1.0, norms, out=np.zeros_like(norms), where=norms > 0
        )
        self._F = feats * inv[:, None]
        ids = list(self.item_features_df[self.id_col])
        self._row_of = {iid: r for r, iid in enumerate(ids)}
        self._row_ids = ids
        self.global_mean_ = (
            float(rating_matrix.matrix.data.mean())
            if rating_matrix.n_ratings
            else 0.0
        )
        return self

    # ------------------------------------------------------------------
    # scoring
    # ------------------------------------------------------------------
    def has_item(self, item_id):
        """Whether ``item_id`` has a content feature vector."""
        return item_id in self._row_of

    def _user_profile(self, user_id):
        """Unit-norm average feature vector of the user's liked items, or None."""
        if not self.known_user(user_id):
            return None
        rows = []
        for iid, rating in self.rating_matrix_.user_history(user_id).items():
            if rating >= self.like_threshold and iid in self._row_of:
                rows.append(self._row_of[iid])
        if not rows:
            return None
        profile = self._F[rows].mean(axis=0)
        norm = np.linalg.norm(profile)
        return profile / norm if norm > 0 else None

    def predict(self, user_id, item_id):
        if item_id not in self._row_of:
            return float(self.global_mean_)
        profile = self._user_profile(user_id)
        if profile is None:
            return float(self.global_mean_)
        sim = float(self._F[self._row_of[item_id]] @ profile)
        # map similarity in [0, 1] onto a rating offset around the global mean
        return float(self.global_mean_ + sim)

    def recommend(self, user_id, k=10, exclude_seen=True, candidate_items=None):
        profile = self._user_profile(user_id)
        if profile is None:
            return []
        if candidate_items is None:
            rows = list(range(len(self._row_ids)))
        else:
            rows = [self._row_of[i] for i in candidate_items if i in self._row_of]
        if not rows:
            return []
        seen = self.seen_items(user_id) if exclude_seen else set()
        scores = self._F[rows] @ profile
        scored = [
            (self._row_ids[r], float(s))
            for r, s in zip(rows, scores)
            if self._row_ids[r] not in seen
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:k]


class DemographicColdStart(BaseRecommender):
    """Segment-popularity recommender for users with no history (new users).

    Parameters
    ----------
    users_df : pandas.DataFrame
        User table; must contain ``id_col`` (matching the rating user ids).
    id_col : str
        Column holding the user id.
    age_col : str, optional
        Numeric age column; bucketed with ``age_bins``. NaNs form their own
        bucket.
    loc_col : str, optional
        Location string column; the country is taken as the text after the last
        comma (matching the Book dataset's ``"city, state, country"`` format).
    age_bins : sequence of int
        Bin edges used to bucket ages.
    """

    def __init__(
        self,
        users_df,
        id_col,
        age_col=None,
        loc_col=None,
        age_bins=(0, 18, 25, 35, 50, 200),
    ):
        self.users_df = users_df
        self.id_col = id_col
        self.age_col = age_col
        self.loc_col = loc_col
        self.age_bins = list(age_bins)
        if age_col is None and loc_col is None:
            raise ValueError("provide age_col and/or loc_col to form segments")

    def _segment_label(self, age, loc):
        if self.age_col is not None:
            if pd.isna(age):
                ab = "age_na"
            else:
                ab = f"age{int(np.digitize([float(age)], self.age_bins)[0])}"
        else:
            ab = "age_all"
        if self.loc_col is not None:
            if pd.isna(loc):
                country = "loc_na"
            else:
                country = str(loc).split(",")[-1].strip().lower() or "loc_na"
        else:
            country = "loc_all"
        return (ab, country)

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        # segment lookup covers every user in the table (incl. those with no ratings)
        segs = {}
        for _, row in self.users_df.iterrows():
            age = row[self.age_col] if self.age_col is not None else np.nan
            loc = row[self.loc_col] if self.loc_col is not None else np.nan
            segs[row[self.id_col]] = self._segment_label(age, loc)
        self._user_segment = segs

        df = rating_matrix.to_dataframe()
        df = df.assign(__seg=df["userid"].map(segs))
        self._segment_pop = {
            seg: g["itemid"].value_counts()
            for seg, g in df.groupby("__seg")
        }
        self._global_pop = df["itemid"].value_counts()
        self._item_mean = df.groupby("itemid")["rating"].mean().to_dict()
        self.global_mean_ = float(df["rating"].mean()) if len(df) else 0.0
        return self

    def _segment_of(self, user_id):
        return self._user_segment.get(user_id)

    def predict(self, user_id, item_id):
        return float(self._item_mean.get(item_id, self.global_mean_))

    def recommend(self, user_id, k=10, exclude_seen=True):
        pop = self._segment_pop.get(self._segment_of(user_id))
        if pop is None or pop.empty:
            pop = self._global_pop
        seen = self.seen_items(user_id) if exclude_seen else set()
        out = []
        for iid, cnt in pop.items():
            if iid in seen:
                continue
            out.append((iid, float(cnt)))
            if len(out) >= k:
                break
        return out


class ColdStartRecommender(BaseRecommender):
    """Router that combines a primary model with cold-start fallbacks.

    Routing for :meth:`recommend`:

    1. known user *with* training history -> ``primary``;
    2. otherwise (new user) -> ``demo_cold`` if provided;
    3. ``item_cold`` (if provided) additionally surfaces brand-new items
       (present in the content table but absent from training) by content;
    4. any shortfall is topped up from ``fallback`` (global popularity) so the
       returned list is **never empty**.

    Parameters
    ----------
    primary : BaseRecommender
        The main collaborative model for warm users.
    item_cold : ItemContentColdStart, optional
        New-item strategy.
    demo_cold : DemographicColdStart, optional
        New-user strategy.
    fallback : BaseRecommender, optional
        Guaranteed last resort; defaults to a fitted
        :class:`~recscratch.adapters.MostPopAdapter`.
    """

    def __init__(self, primary, item_cold=None, demo_cold=None, fallback=None):
        self.primary = primary
        self.item_cold = item_cold
        self.demo_cold = demo_cold
        self.fallback = fallback

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        for comp in (self.primary, self.item_cold, self.demo_cold):
            if comp is not None and getattr(comp, "rating_matrix_", None) is None:
                comp.fit(rating_matrix)
        if self.fallback is None:
            self.fallback = MostPopAdapter()
        if getattr(self.fallback, "rating_matrix_", None) is None:
            self.fallback.fit(rating_matrix)
        return self

    def _cold_items(self):
        """New items: in the content table but not in the training catalogue."""
        rm = self.rating_matrix_
        return [i for i in self.item_cold._row_of if i not in rm.item_index]

    @staticmethod
    def _merge(primary, extra):
        have = {i for i, _ in primary}
        out = list(primary)
        for iid, sc in extra:
            if iid not in have:
                out.append((iid, float(sc)))
                have.add(iid)
        return out

    def _topup(self, recs, user_id, k, exclude_seen):
        if len(recs) >= k:
            return recs
        have = {i for i, _ in recs}
        seen = self.seen_items(user_id) if exclude_seen else set()
        for iid, sc in self.fallback.recommend(
            user_id, k=k * 3, exclude_seen=exclude_seen
        ):
            if iid in have or iid in seen:
                continue
            recs.append((iid, float(sc)))
            have.add(iid)
            if len(recs) >= k:
                break
        return recs

    def recommend(self, user_id, k=10, exclude_seen=True):
        recs = []
        has_history = (
            self.known_user(user_id) and len(self.seen_items(user_id)) > 0
        )
        if has_history:
            recs = list(
                self.primary.recommend(user_id, k=k, exclude_seen=exclude_seen)
            )
        elif self.demo_cold is not None:
            recs = list(
                self.demo_cold.recommend(user_id, k=k, exclude_seen=exclude_seen)
            )
        if self.item_cold is not None:
            cold_candidates = self._cold_items()
            if cold_candidates:
                cold_recs = self.item_cold.recommend(
                    user_id,
                    k=k,
                    exclude_seen=exclude_seen,
                    candidate_items=cold_candidates,
                )
                recs = self._merge(recs, cold_recs)
        recs = self._topup(recs, user_id, k, exclude_seen)
        return recs[:k]

    def predict(self, user_id, item_id):
        if self.known_user(user_id) and self.known_item(item_id):
            return float(self.primary.predict(user_id, item_id))
        if self.item_cold is not None and self.item_cold.has_item(item_id):
            return float(self.item_cold.predict(user_id, item_id))
        return float(self.fallback.predict(user_id, item_id))
