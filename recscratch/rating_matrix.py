"""Data abstraction layer: the :class:`RatingMatrix`.

``RatingMatrix`` is the single source of truth for user-item rating data in the
framework. It wraps a long-form ``DataFrame`` (standardized to the columns
``userid``/``itemid``/``rating`` and an optional ``timestamp``) and exposes:

* a :mod:`scipy.sparse` ``csr_matrix`` (users x items) for the matrix-factorization
  model and the similarity routines;
* rating normalization (mean-centering, z-score, min-max) with an inverse
  transform so predictions can be returned on the raw scale;
* train/test splitting (random, leave-one-out, temporal);
* dataset statistics (density, rating distribution, per-user / per-item activity);
* a ``to_dataframe`` bridge so the legacy DataFrame-based models keep working.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class RatingMatrix:
    """Sparse user-item rating container with normalization, splits and stats.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-form interactions. By default columns are ``userid``/``itemid``/
        ``rating`` (the format produced by
        :func:`recscratch.utils.processing.rating_processing`). Use the ``*_col``
        arguments to map other column names.
    user_col, item_col, rating_col : str
        Column names to read from ``df``.
    timestamp_col : str, optional
        Timestamp column; required for :meth:`split_temporal`.
    """

    def __init__(
        self,
        df,
        user_col="userid",
        item_col="itemid",
        rating_col="rating",
        timestamp_col=None,
    ):
        cols = {user_col: "userid", item_col: "itemid", rating_col: "rating"}
        keep = [user_col, item_col, rating_col]
        if timestamp_col is not None:
            cols[timestamp_col] = "timestamp"
            keep.append(timestamp_col)
        data = df[keep].rename(columns=cols).copy()
        data["rating"] = data["rating"].astype(float)
        # collapse accidental duplicate (user, item) pairs, keeping the latest
        data = data.drop_duplicates(subset=["userid", "itemid"], keep="last")
        data = data.reset_index(drop=True)
        self._df = data
        self.has_timestamp = "timestamp" in data.columns

        # id <-> contiguous index encoders (sorted for determinism)
        self.user_ids = np.unique(data["userid"].values)
        self.item_ids = np.unique(data["itemid"].values)
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.item_index = {iid: i for i, iid in enumerate(self.item_ids)}

        rows = data["userid"].map(self.user_index).to_numpy()
        cols_idx = data["itemid"].map(self.item_index).to_numpy()
        vals = data["rating"].to_numpy(dtype=float)
        self.matrix = csr_matrix(
            (vals, (rows, cols_idx)),
            shape=(len(self.user_ids), len(self.item_ids)),
        )

        # normalization metadata (set by ``normalize``)
        self.normalization = None

    # ------------------------------------------------------------------
    # Basic dimensions
    # ------------------------------------------------------------------
    @property
    def n_users(self):
        return len(self.user_ids)

    @property
    def n_items(self):
        return len(self.item_ids)

    @property
    def n_ratings(self):
        return int(self.matrix.nnz)

    def __repr__(self):
        return (
            f"RatingMatrix(n_users={self.n_users}, n_items={self.n_items}, "
            f"n_ratings={self.n_ratings}, density={self.density():.4%})"
        )

    # ------------------------------------------------------------------
    # Access / bridges
    # ------------------------------------------------------------------
    def to_dataframe(self):
        """Return a copy of the standardized long-form DataFrame.

        This is the bridge consumed by the legacy DataFrame-based models
        (``MeanRating``/``MostPop``/``UserKNN``/``ItemKNN``).
        """
        return self._df.copy()

    def get_user_vector(self, user_id):
        """Dense rating vector (length ``n_items``); 0 marks a missing rating."""
        idx = self.user_index[user_id]
        return self.matrix.getrow(idx).toarray().ravel()

    def get_item_vector(self, item_id):
        """Dense rating vector (length ``n_users``); 0 marks a missing rating."""
        idx = self.item_index[item_id]
        return self.matrix.getcol(idx).toarray().ravel()

    def user_history(self, user_id):
        """``{item_id: rating}`` for the items a user has rated."""
        idx = self.user_index[user_id]
        row = self.matrix.getrow(idx).tocoo()
        return {self.item_ids[c]: v for c, v in zip(row.col, row.data)}

    def item_history(self, item_id):
        """``{user_id: rating}`` for the users who rated an item."""
        idx = self.item_index[item_id]
        col = self.matrix.getcol(idx).tocoo()
        return {self.user_ids[r]: v for r, v in zip(col.row, col.data)}

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def density(self):
        """Fraction of filled cells: ``n_ratings / (n_users * n_items)``."""
        total = self.n_users * self.n_items
        return self.n_ratings / total if total else 0.0

    def user_activity(self):
        """Ratings-count per user as a descending ``pandas.Series`` (by id)."""
        return self._df.groupby("userid").size().sort_values(ascending=False)

    def item_popularity(self):
        """Ratings-count per item as a descending ``pandas.Series`` (by id)."""
        return self._df.groupby("itemid").size().sort_values(ascending=False)

    def stats(self):
        """Return a dictionary of summary statistics for the dataset."""
        per_user = self.user_activity()
        per_item = self.item_popularity()
        ratings = self._df["rating"]
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_ratings": self.n_ratings,
            "density": self.density(),
            "sparsity": 1.0 - self.density(),
            "rating_mean": float(ratings.mean()),
            "rating_std": float(ratings.std()),
            "rating_min": float(ratings.min()),
            "rating_max": float(ratings.max()),
            "ratings_per_user_mean": float(per_user.mean()),
            "ratings_per_user_median": float(per_user.median()),
            "ratings_per_user_min": int(per_user.min()),
            "ratings_per_user_max": int(per_user.max()),
            "ratings_per_item_mean": float(per_item.mean()),
            "ratings_per_item_median": float(per_item.median()),
            "ratings_per_item_min": int(per_item.min()),
            "ratings_per_item_max": int(per_item.max()),
        }

    def summary(self):
        """Return a human-readable multi-line summary string."""
        s = self.stats()
        return (
            "RatingMatrix summary\n"
            "--------------------\n"
            f"users x items        : {s['n_users']} x {s['n_items']}\n"
            f"ratings              : {s['n_ratings']}\n"
            f"density / sparsity   : {s['density']:.4%} / {s['sparsity']:.4%}\n"
            f"rating min/mean/max  : {s['rating_min']:.2f} / "
            f"{s['rating_mean']:.2f} / {s['rating_max']:.2f}  "
            f"(std {s['rating_std']:.2f})\n"
            f"ratings/user min/med/max : {s['ratings_per_user_min']} / "
            f"{s['ratings_per_user_median']:.0f} / {s['ratings_per_user_max']}\n"
            f"ratings/item min/med/max : {s['ratings_per_item_min']} / "
            f"{s['ratings_per_item_median']:.0f} / {s['ratings_per_item_max']}"
        )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    def normalize(self, method="mean"):
        """Return a normalized copy of this matrix.

        Parameters
        ----------
        method : {'mean', 'zscore', 'minmax'}
            * ``mean``   - subtract each user's mean rating (mean-centering).
            * ``zscore`` - ``(r - user_mean) / user_std`` per user.
            * ``minmax`` - scale all ratings to ``[0, 1]`` with the global range.

        The returned object carries the parameters needed by
        :meth:`denormalize` so predictions can be mapped back to the raw scale.
        """
        df = self._df.copy()
        meta = {"method": method, "global_mean": float(df["rating"].mean())}

        if method == "mean":
            means = df.groupby("userid")["rating"].mean()
            meta["user_means"] = means.to_dict()
            df["rating"] = df["rating"] - df["userid"].map(means)
        elif method == "zscore":
            means = df.groupby("userid")["rating"].mean()
            stds = df.groupby("userid")["rating"].std().fillna(0.0)
            stds_safe = stds.replace(0.0, 1.0)
            meta["user_means"] = means.to_dict()
            meta["user_stds"] = stds_safe.to_dict()
            df["rating"] = (df["rating"] - df["userid"].map(means)) / df[
                "userid"
            ].map(stds_safe)
        elif method == "minmax":
            rmin = float(df["rating"].min())
            rmax = float(df["rating"].max())
            span = rmax - rmin if rmax > rmin else 1.0
            meta["min"] = rmin
            meta["max"] = rmax
            meta["span"] = span
            df["rating"] = (df["rating"] - rmin) / span
        else:
            raise ValueError(
                f"unknown normalization method {method!r}; "
                "expected 'mean', 'zscore' or 'minmax'"
            )

        ts = "timestamp" if self.has_timestamp else None
        out = RatingMatrix(df, timestamp_col=ts)
        out.normalization = meta
        return out

    def denormalize(self, value, user_id):
        """Map a value on the normalized scale back to the raw rating scale.

        If this matrix was not produced by :meth:`normalize`, returns ``value``
        unchanged (identity), so models can call it unconditionally.
        """
        meta = self.normalization
        if meta is None:
            return value
        method = meta["method"]
        if method == "mean":
            return value + meta["user_means"].get(user_id, meta["global_mean"])
        if method == "zscore":
            mean = meta["user_means"].get(user_id, meta["global_mean"])
            std = meta["user_stds"].get(user_id, 1.0)
            return value * std + mean
        if method == "minmax":
            return value * meta["span"] + meta["min"]
        return value

    # ------------------------------------------------------------------
    # Train / test splitting
    # ------------------------------------------------------------------
    def _wrap(self, df):
        ts = "timestamp" if self.has_timestamp else None
        return RatingMatrix(df, timestamp_col=ts)

    def split_random(self, test_size=0.2, seed=None):
        """Random row-wise hold-out split.

        Returns ``(train, test)`` as two :class:`RatingMatrix` objects.
        """
        shuffled = self._df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n_test = int(round(len(shuffled) * test_size))
        test_df = shuffled.iloc[:n_test]
        train_df = shuffled.iloc[n_test:]
        return self._wrap(train_df), self._wrap(test_df)

    def split_leave_one_out(self, seed=None):
        """Hold out exactly one rating per user.

        The most recent interaction (by ``timestamp``) is held out when
        timestamps are available, otherwise a random one. Users with a single
        rating stay entirely in the training set. Returns ``(train, test)``.
        """
        rng = np.random.default_rng(seed)
        test_idx = []
        for _, group in self._df.groupby("userid"):
            if len(group) < 2:
                continue  # cannot hold one out without emptying the user
            if self.has_timestamp:
                chosen = group["timestamp"].idxmax()
            else:
                chosen = rng.choice(group.index.to_numpy())
            test_idx.append(int(chosen))
        test_df = self._df.loc[test_idx]
        train_df = self._df.drop(index=test_idx)
        return self._wrap(train_df), self._wrap(test_df)

    def split_temporal(self, test_size=0.2):
        """Chronological hold-out: the most recent ``test_size`` fraction is test.

        Requires a ``timestamp`` column (raises ``ValueError`` otherwise, e.g.
        for the Book dataset which has no timestamps). Returns ``(train, test)``.
        """
        if not self.has_timestamp:
            raise ValueError(
                "split_temporal requires a timestamp column; this RatingMatrix "
                "has none (pass timestamp_col when constructing it)"
            )
        ordered = self._df.sort_values("timestamp").reset_index(drop=True)
        n_test = int(round(len(ordered) * test_size))
        split_at = len(ordered) - n_test
        train_df = ordered.iloc[:split_at]
        test_df = ordered.iloc[split_at:]
        return self._wrap(train_df), self._wrap(test_df)
