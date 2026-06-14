"""Unified evaluation: one call produces a full report of every metric.

The :class:`Evaluator` is constructed from a train/test pair of
:class:`~recscratch.rating_matrix.RatingMatrix` objects and a relevance
threshold (a held-out rating ``>= threshold`` counts as a "relevant" item for
ranking metrics). Given any model implementing
:class:`~recscratch.base.BaseRecommender` it computes:

* rating-prediction metrics (RMSE, MAE) over the held-out ``(user, item)`` pairs;
* top-N ranking metrics at one or more ``k`` (Precision, Recall, NDCG, Hit Rate,
  MAP, Coverage).

It also returns the *data* behind two common visualizations (no plotting library
required): :meth:`over_k` (metric value vs. ``k``) and :meth:`by_group`
(performance broken down by user activity).
"""

import numpy as np
import pandas as pd

from recscratch import metrics as M


class Evaluator:
    """Run all standard metrics for a recommender in one place.

    Parameters
    ----------
    train, test : RatingMatrix
        Training and held-out interactions.
    relevance_threshold : float
        Minimum held-out rating for an item to be considered relevant when
        computing ranking metrics. Use ``4.0`` for MovieLens (0.5-5) and ``8.0``
        for the Book dataset (0-10).
    """

    def __init__(self, train, test, relevance_threshold=4.0):
        self.train = train
        self.test = test
        self.relevance_threshold = relevance_threshold

        test_df = test.to_dataframe()
        self._test_pairs = test_df[["userid", "itemid", "rating"]]
        # relevant held-out items per user
        rel = test_df[test_df["rating"] >= relevance_threshold]
        self._relevant = {
            u: set(g["itemid"]) for u, g in rel.groupby("userid")
        }
        # users we can score for ranking (have at least one relevant held-out item)
        self._eval_users = list(self._relevant.keys())
        self._catalog = set(train.item_ids.tolist())

    # ------------------------------------------------------------------
    # rating prediction
    # ------------------------------------------------------------------
    def rating_metrics(self, model):
        """Return ``{'RMSE': ..., 'MAE': ...}`` over the held-out ratings."""
        users = self._test_pairs["userid"].to_numpy()
        items = self._test_pairs["itemid"].to_numpy()
        truth = self._test_pairs["rating"].to_numpy(dtype=float)
        preds = np.array(
            [model.predict(u, i) for u, i in zip(users, items)], dtype=float
        )
        return {"RMSE": M.rmse(truth, preds), "MAE": M.mae(truth, preds)}

    # ------------------------------------------------------------------
    # ranking
    # ------------------------------------------------------------------
    def _recommendation_lists(self, model, k):
        return {u: model.recommend(u, k=k) for u in self._eval_users}

    def ranking_metrics(self, model, k_values=(5, 10, 20)):
        """Return ranking metrics at each ``k`` as ``{k: {metric: value}}``."""
        max_k = max(k_values)
        recs = self._recommendation_lists(model, max_k)
        out = {}
        for k in k_values:
            sliced = {u: recs[u][:k] for u in self._eval_users}
            per_user = {
                "Precision": [],
                "Recall": [],
                "NDCG": [],
                "HitRate": [],
            }
            for u in self._eval_users:
                rel = self._relevant[u]
                rec = sliced[u]
                per_user["Precision"].append(M.precision_at_k(rec, rel, k))
                per_user["Recall"].append(M.recall_at_k(rec, rel, k))
                per_user["NDCG"].append(M.ndcg_at_k(rec, rel, k))
                per_user["HitRate"].append(M.hit_rate_at_k(rec, rel, k))
            out[k] = {
                "Precision": float(np.mean(per_user["Precision"])),
                "Recall": float(np.mean(per_user["Recall"])),
                "NDCG": float(np.mean(per_user["NDCG"])),
                "HitRate": float(np.mean(per_user["HitRate"])),
                "MAP": M.map_at_k(sliced, self._relevant, k),
                "Coverage": M.coverage(list(sliced.values()), self._catalog),
            }
        return out

    # ------------------------------------------------------------------
    # combined report
    # ------------------------------------------------------------------
    def evaluate(self, model, k_values=(5, 10, 20)):
        """Compute every metric and return a flat ``{name: value}`` dict.

        Keys are ``RMSE``, ``MAE`` and ``<Metric>@<k>`` for the ranking metrics.
        """
        report = {}
        report.update(self.rating_metrics(model))
        ranking = self.ranking_metrics(model, k_values)
        for k in k_values:
            for name, value in ranking[k].items():
                report[f"{name}@{k}"] = value
        return report

    def report(self, model, k_values=(5, 10, 20), name=None):
        """Return a human-readable multi-line report string."""
        res = self.evaluate(model, k_values)
        title = name or model.__class__.__name__
        lines = [f"Evaluation report: {title}", "=" * (19 + len(title))]
        lines.append(f"RMSE = {res['RMSE']:.4f}    MAE = {res['MAE']:.4f}")
        header = "metric  " + "".join(f"@{k:<8}" for k in k_values)
        lines.append("")
        lines.append(header)
        lines.append("-" * len(header))
        for metric in ["Precision", "Recall", "NDCG", "HitRate", "MAP", "Coverage"]:
            row = f"{metric:<8}" + "".join(
                f"{res[f'{metric}@{k}']:<9.4f}" for k in k_values
            )
            lines.append(row)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # data behind the visualizations
    # ------------------------------------------------------------------
    def over_k(self, model, k_values=(1, 5, 10, 20, 50)):
        """Tidy DataFrame ``[k, metric, value]`` (metric-vs-k curve data)."""
        ranking = self.ranking_metrics(model, k_values)
        records = []
        for k in k_values:
            for metric, value in ranking[k].items():
                records.append({"k": k, "metric": metric, "value": value})
        return pd.DataFrame.from_records(records)

    def by_group(self, model, k=10, n_groups=4):
        """Ranking performance broken down by user training-activity group.

        Users are bucketed into ``n_groups`` quantile groups by how many ratings
        they have in the training set (new/cold users fall in the lowest group).
        Returns a DataFrame with one row per group.
        """
        activity = self.train.user_activity()  # Series id -> count (desc)
        recs = self._recommendation_lists(model, k)

        rows = []
        for u in self._eval_users:
            rows.append(
                {
                    "userid": u,
                    "activity": int(activity.get(u, 0)),
                    "Precision": M.precision_at_k(recs[u], self._relevant[u], k),
                    "Recall": M.recall_at_k(recs[u], self._relevant[u], k),
                    "NDCG": M.ndcg_at_k(recs[u], self._relevant[u], k),
                    "HitRate": M.hit_rate_at_k(recs[u], self._relevant[u], k),
                }
            )
        df = pd.DataFrame(rows)
        if df.empty:
            return df

        try:
            df["group"] = pd.qcut(
                df["activity"], q=n_groups, duplicates="drop"
            )
        except ValueError:
            # too few distinct activity values for the requested number of bins
            df["group"] = pd.cut(df["activity"], bins=min(n_groups, df["activity"].nunique()))

        grouped = (
            df.groupby("group", observed=True)
            .agg(
                n_users=("userid", "count"),
                Precision=("Precision", "mean"),
                Recall=("Recall", "mean"),
                NDCG=("NDCG", "mean"),
                HitRate=("HitRate", "mean"),
            )
            .reset_index()
        )
        grouped.insert(0, "k", k)
        return grouped
