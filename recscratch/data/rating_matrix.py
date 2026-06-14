"""
RatingMatrix: Data abstraction layer for user-item rating data.

Encapsulates sparse matrix storage, normalization, train/test splitting,
and statistical analysis of recommendation datasets.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from typing import Optional, Tuple, Dict, Any, List


class RatingMatrix:
    """Encapsulates user-item rating data with sparse matrix storage.

    Attributes:
        sparse_matrix: scipy.sparse.csr_matrix of shape (n_users, n_items)
        df: Original DataFrame with standardized columns (userid, itemid, rating)
        user_id_map: Mapping from internal index → original user ID
        item_id_map: Mapping from internal index → original item ID
        user_to_idx: Mapping from original user ID → internal index
        item_to_idx: Mapping from original item ID → internal index
    """

    def __init__(
        self,
        df: pd.DataFrame,
        user_col: str = "userid",
        item_col: str = "itemid",
        rating_col: str = "rating",
        timestamp_col: Optional[str] = None,
    ):
        """Build a RatingMatrix from a DataFrame.

        Args:
            df: DataFrame containing at least user, item, and rating columns.
            user_col: Name of the user ID column.
            item_col: Name of the item ID column.
            rating_col: Name of the rating column.
            timestamp_col: Optional name of the timestamp column.
        """
        # Standardize column names
        rename_map = {user_col: "userid", item_col: "itemid", rating_col: "rating"}
        if timestamp_col:
            rename_map[timestamp_col] = "timestamp"
        self.df = df.rename(columns=rename_map).copy()

        # Build ID mappings (contiguous integer indices)
        unique_users = sorted(self.df["userid"].unique())
        unique_items = sorted(self.df["itemid"].unique())

        self.user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        self.item_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
        self.user_id_map = {idx: uid for uid, idx in self.user_to_idx.items()}
        self.item_id_map = {idx: iid for iid, idx in self.item_to_idx.items()}

        self.n_users = len(unique_users)
        self.n_items = len(unique_items)

        # Build sparse matrix
        user_indices = self.df["userid"].map(self.user_to_idx).values
        item_indices = self.df["itemid"].map(self.item_to_idx).values
        rating_values = self.df["rating"].values.astype(np.float64)

        self.sparse_matrix = csr_matrix(
            (rating_values, (user_indices, item_indices)),
            shape=(self.n_users, self.n_items),
        )

        self._has_timestamp = "timestamp" in self.df.columns

    # ------------------------------------------------------------------ #
    #  Normalization
    # ------------------------------------------------------------------ #

    def normalize(self, method: str = "user_mean") -> "RatingMatrix":
        """Return a new RatingMatrix with normalized ratings.

        Args:
            method: One of 'user_mean', 'zscore', 'global_mean'.
                - user_mean: subtract each user's mean rating
                - zscore: subtract user mean, divide by user std
                - global_mean: subtract global mean rating
        """
        df = self.df.copy()

        if method == "user_mean":
            user_means = df.groupby("userid")["rating"].transform("mean")
            df["rating"] = df["rating"] - user_means

        elif method == "zscore":
            user_stats = df.groupby("userid")["rating"].agg(["mean", "std"])
            user_stats["std"] = user_stats["std"].replace(0, 1)  # avoid div by zero
            df = df.merge(user_stats, on="userid", suffixes=("", "_stats"))
            df["rating"] = (df["rating"] - df["mean"]) / df["std"]
            df = df.drop(columns=["mean", "std"])

        elif method == "global_mean":
            global_mean = df["rating"].mean()
            df["rating"] = df["rating"] - global_mean

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        # Rebuild from normalized DataFrame
        return RatingMatrix._from_normalized(df, self)

    @classmethod
    def _from_normalized(cls, df: pd.DataFrame, original: "RatingMatrix") -> "RatingMatrix":
        """Build a RatingMatrix reusing ID mappings from an existing one."""
        obj = cls.__new__(cls)
        obj.df = df
        obj.user_to_idx = original.user_to_idx
        obj.item_to_idx = original.item_to_idx
        obj.user_id_map = original.user_id_map
        obj.item_id_map = original.item_id_map
        obj.n_users = original.n_users
        obj.n_items = original.n_items
        obj._has_timestamp = original._has_timestamp

        user_indices = df["userid"].map(obj.user_to_idx).values
        item_indices = df["itemid"].map(obj.item_to_idx).values
        rating_values = df["rating"].values.astype(np.float64)

        obj.sparse_matrix = csr_matrix(
            (rating_values, (user_indices, item_indices)),
            shape=(obj.n_users, obj.n_items),
        )
        return obj

    # ------------------------------------------------------------------ #
    #  Splitting
    # ------------------------------------------------------------------ #

    def split_random(
        self, test_ratio: float = 0.2, seed: int = 42
    ) -> Tuple["RatingMatrix", "RatingMatrix"]:
        """Random train/test split."""
        rng = np.random.RandomState(seed)
        mask = rng.rand(len(self.df)) < (1 - test_ratio)
        train_df = self.df[mask].reset_index(drop=True)
        test_df = self.df[~mask].reset_index(drop=True)
        return self._build_split(train_df, test_df)

    def split_leave_one_out(self) -> Tuple["RatingMatrix", "RatingMatrix"]:
        """Leave-one-out split: each user's last interaction goes to test."""
        df = self.df.copy()
        if self._has_timestamp:
            df = df.sort_values(["userid", "timestamp"])
        # Take the last row per user as test
        test_df = df.groupby("userid").tail(1).reset_index(drop=True)
        test_indices = test_df.index
        train_df = df.drop(test_indices).reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        return self._build_split(train_df, test_df)

    def split_temporal(
        self, test_ratio: float = 0.2
    ) -> Tuple["RatingMatrix", "RatingMatrix"]:
        """Temporal split: sort by timestamp, last test_ratio goes to test.

        Requires that the RatingMatrix was created with a timestamp_col.
        """
        if not self._has_timestamp:
            raise ValueError("Temporal split requires a timestamp column.")
        df = self.df.sort_values("timestamp").reset_index(drop=True)
        split_idx = int(len(df) * (1 - test_ratio))
        train_df = df.iloc[:split_idx].reset_index(drop=True)
        test_df = df.iloc[split_idx:].reset_index(drop=True)
        return self._build_split(train_df, test_df)

    def _build_split(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Tuple["RatingMatrix", "RatingMatrix"]:
        """Create train/test RatingMatrix pair sharing the same ID mappings."""
        train_rm = self._rebuild_from_df(train_df)
        test_rm = self._rebuild_from_df(test_df)
        return train_rm, test_rm

    def _rebuild_from_df(self, df: pd.DataFrame) -> "RatingMatrix":
        """Rebuild a RatingMatrix from a subset DataFrame, keeping original mappings."""
        obj = RatingMatrix.__new__(RatingMatrix)
        obj.df = df.copy()
        obj.user_to_idx = self.user_to_idx
        obj.item_to_idx = self.item_to_idx
        obj.user_id_map = self.user_id_map
        obj.item_id_map = self.item_id_map
        obj.n_users = self.n_users
        obj.n_items = self.n_items
        obj._has_timestamp = self._has_timestamp

        # Filter to only rows with known users/items
        valid_users = df["userid"].isin(self.user_to_idx)
        valid_items = df["itemid"].isin(self.item_to_idx)
        valid_df = df[valid_users & valid_items]

        user_indices = valid_df["userid"].map(self.user_to_idx).values
        item_indices = valid_df["itemid"].map(self.item_to_idx).values
        rating_values = valid_df["rating"].values.astype(np.float64)

        obj.sparse_matrix = csr_matrix(
            (rating_values, (user_indices, item_indices)),
            shape=(self.n_users, self.n_items),
        )
        return obj

    # ------------------------------------------------------------------ #
    #  Statistics
    # ------------------------------------------------------------------ #

    def stats(self) -> Dict[str, Any]:
        """Compute dataset statistics."""
        n_ratings = len(self.df)
        total_cells = self.n_users * self.n_items
        density = n_ratings / total_cells if total_cells > 0 else 0

        user_counts = self.df.groupby("userid").size()
        item_counts = self.df.groupby("itemid").size()

        return {
            "num_users": self.n_users,
            "num_items": self.n_items,
            "num_ratings": n_ratings,
            "density": density,
            "sparsity": 1 - density,
            "rating_mean": float(self.df["rating"].mean()),
            "rating_std": float(self.df["rating"].std()),
            "rating_min": float(self.df["rating"].min()),
            "rating_max": float(self.df["rating"].max()),
            "user_activity": {
                "mean": float(user_counts.mean()),
                "median": float(user_counts.median()),
                "min": int(user_counts.min()),
                "max": int(user_counts.max()),
            },
            "item_popularity": {
                "mean": float(item_counts.mean()),
                "median": float(item_counts.median()),
                "min": int(item_counts.min()),
                "max": int(item_counts.max()),
            },
        }

    def print_stats(self) -> None:
        """Pretty-print dataset statistics."""
        s = self.stats()
        print("=" * 50)
        print("  RatingMatrix Statistics")
        print("=" * 50)
        print(f"  Users:        {s['num_users']:,}")
        print(f"  Items:        {s['num_items']:,}")
        print(f"  Ratings:      {s['num_ratings']:,}")
        print(f"  Density:      {s['density']:.4%}")
        print(f"  Sparsity:     {s['sparsity']:.4%}")
        print(f"  Rating range: [{s['rating_min']:.2f}, {s['rating_max']:.2f}]")
        print(f"  Rating mean:  {s['rating_mean']:.3f} ± {s['rating_std']:.3f}")
        print("-" * 50)
        ua = s["user_activity"]
        print(f"  User activity:  mean={ua['mean']:.1f}, "
              f"median={ua['median']:.0f}, range=[{ua['min']}, {ua['max']}]")
        ip = s["item_popularity"]
        print(f"  Item popularity: mean={ip['mean']:.1f}, "
              f"median={ip['median']:.0f}, range=[{ip['min']}, {ip['max']}]")
        print("=" * 50)

    # ------------------------------------------------------------------ #
    #  Utility
    # ------------------------------------------------------------------ #

    def to_dense(self) -> np.ndarray:
        """Return the full dense rating matrix (n_users × n_items). Zeros for missing."""
        return self.sparse_matrix.toarray()

    def get_user_items(self, user_id) -> List:
        """Get list of (item_id, rating) pairs for a given user (original IDs)."""
        if user_id not in self.user_to_idx:
            return []
        uidx = self.user_to_idx[user_id]
        row = self.sparse_matrix[uidx]
        items = []
        for iidx in row.nonzero()[1]:
            items.append((self.item_id_map[iidx], row[0, iidx]))
        return items

    def get_item_users(self, item_id) -> List:
        """Get list of (user_id, rating) pairs for a given item (original IDs)."""
        if item_id not in self.item_to_idx:
            return []
        iidx = self.item_to_idx[item_id]
        col = self.sparse_matrix[:, iidx]
        users = []
        for uidx in col.nonzero()[0]:
            users.append((self.user_id_map[uidx], col[uidx, 0]))
        return users

    def get_rating(self, user_id, item_id) -> Optional[float]:
        """Get a single rating. Returns None if not found."""
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx:
            return None
        uidx = self.user_to_idx[user_id]
        iidx = self.item_to_idx[item_id]
        val = self.sparse_matrix[uidx, iidx]
        return float(val) if val != 0 else None

    def __repr__(self) -> str:
        return (
            f"RatingMatrix(users={self.n_users}, items={self.n_items}, "
            f"ratings={len(self.df)}, density={self.stats()['density']:.4%})"
        )
