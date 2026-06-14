"""From-scratch matrix factorization (the "SVD" family of recommenders).

This implements the biased latent-factor model popularised as *FunkSVD*:

    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

where ``mu`` is the global mean, ``b_u``/``b_i`` are user/item bias terms and
``p_u``/``q_i`` are the latent factor vectors. Parameters are learned by
mini-batch stochastic gradient descent on the regularized squared error over the
*observed* ratings::

    min  sum_(u,i in observed) (r_ui - r_hat_ui)^2
         + reg * (||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2)

The maths is written out explicitly with NumPy (no ML library) so it can be read
as a teaching reference, while still being fast enough to train on the full
MovieLens ratings file.
"""

import numpy as np

from recscratch.base import BaseRecommender


class MatrixFactorization(BaseRecommender):
    """Biased latent-factor model trained by gradient descent.

    Parameters
    ----------
    n_factors : int
        Dimensionality of the latent factor vectors.
    lr : float
        Learning rate (step size) applied per mini-batch update.
    reg : float
        L2 regularization strength. It is charged once per rating-touch so that
        heavily-rated users/items are shrunk proportionally more than rarely-rated
        ones -- this is what stops low-support items from dominating the rankings.
    n_epochs : int
        Number of passes over the (reshuffled) observed ratings.
    batch_size : int
        Number of observations per mini-batch SGD update.
    init_std : float
        Standard deviation of the Gaussian used to initialize factors.
    seed : int, optional
        Random seed for reproducible initialization and shuffling.
    verbose : bool
        Print the training RMSE each epoch.
    """

    def __init__(
        self,
        n_factors=50,
        lr=0.005,
        reg=0.02,
        n_epochs=20,
        batch_size=256,
        init_std=0.1,
        seed=None,
        verbose=False,
    ):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.init_std = init_std
        self.seed = seed
        self.verbose = verbose

    def fit(self, rating_matrix):
        self.rating_matrix_ = rating_matrix
        rng = np.random.default_rng(self.seed)

        coo = rating_matrix.matrix.tocoo()
        u_all = coo.row.astype(np.intp)
        i_all = coo.col.astype(np.intp)
        r_all = coo.data.astype(float)
        n_obs = len(r_all)

        n_users = rating_matrix.n_users
        n_items = rating_matrix.n_items

        self.global_mean_ = float(r_all.mean()) if n_obs else 0.0
        self.bu_ = np.zeros(n_users)
        self.bi_ = np.zeros(n_items)
        self.P_ = rng.normal(0.0, self.init_std, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0.0, self.init_std, size=(n_items, self.n_factors))

        self.train_rmse_ = []
        if n_obs == 0:
            return self

        batch_size = min(self.batch_size, n_obs)
        for epoch in range(self.n_epochs):
            order = rng.permutation(n_obs)  # reshuffle the observations each epoch
            for start in range(0, n_obs, batch_size):
                idx = order[start:start + batch_size]
                u, i, r = u_all[idx], i_all[idx], r_all[idx]

                P_u = self.P_[u]                       # (B, f)
                Q_i = self.Q_[i]                       # (B, f)
                err = r - (
                    self.global_mean_
                    + self.bu_[u]
                    + self.bi_[i]
                    + np.einsum("ij,ij->i", P_u, Q_i)
                )                                      # (B,)

                # sum the squared-error gradient over the batch; np.add.at
                # accumulates correctly when a user/item appears more than once.
                gbu = np.zeros(n_users)
                np.add.at(gbu, u, err)
                gbi = np.zeros(n_items)
                np.add.at(gbi, i, err)
                gP = np.zeros_like(self.P_)
                np.add.at(gP, u, err[:, None] * Q_i)
                gQ = np.zeros_like(self.Q_)
                np.add.at(gQ, i, err[:, None] * P_u)

                # how many ratings in this batch touch each user / item, so the
                # L2 penalty is charged once per rating (support-proportional
                # shrinkage). This is the fix for rare items dominating the
                # top-N: a 1-rating item is regularized as a single rating rather
                # than being equalized with a heavily-rated one.
                cu = np.bincount(u, minlength=n_users)
                ci = np.bincount(i, minlength=n_items)

                self.bu_ += self.lr * (gbu - self.reg * cu * self.bu_)
                self.bi_ += self.lr * (gbi - self.reg * ci * self.bi_)
                self.P_ += self.lr * (gP - self.reg * cu[:, None] * self.P_)
                self.Q_ += self.lr * (gQ - self.reg * ci[:, None] * self.Q_)

            # full-pass training RMSE for monitoring / the learning curve
            pred = (
                self.global_mean_
                + self.bu_[u_all]
                + self.bi_[i_all]
                + np.einsum("ij,ij->i", self.P_[u_all], self.Q_[i_all])
            )
            rmse = float(np.sqrt(np.mean((r_all - pred) ** 2)))
            self.train_rmse_.append(rmse)
            if self.verbose:
                print(f"epoch {epoch + 1:>3}/{self.n_epochs}  train RMSE={rmse:.4f}")

        return self

    # ------------------------------------------------------------------
    # internal scoring (on the training/normalized scale)
    # ------------------------------------------------------------------
    def _raw_user_scores(self, u):
        """Score every item for internal user index ``u`` (training scale)."""
        return self.global_mean_ + self.bu_[u] + self.bi_ + self.Q_ @ self.P_[u]

    # ------------------------------------------------------------------
    # BaseRecommender API
    # ------------------------------------------------------------------
    def predict(self, user_id, item_id):
        rm = self.rating_matrix_
        ku = user_id in rm.user_index
        ki = item_id in rm.item_index
        score = self.global_mean_
        if ku:
            score += self.bu_[rm.user_index[user_id]]
        if ki:
            score += self.bi_[rm.item_index[item_id]]
        if ku and ki:
            u, i = rm.user_index[user_id], rm.item_index[item_id]
            score += float(self.P_[u] @ self.Q_[i])
        # map back to the raw rating scale if the data was normalized
        return float(rm.denormalize(score, user_id))

    def recommend(self, user_id, k=10, exclude_seen=True):
        rm = self.rating_matrix_
        if user_id not in rm.user_index:
            return []  # unknown user -> defer to cold-start strategies
        u = rm.user_index[user_id]
        scores = self._raw_user_scores(u)
        if exclude_seen:
            seen = rm.matrix.getrow(u).indices
            scores = scores.copy()
            scores[seen] = -np.inf
        k = min(k, np.isfinite(scores).sum())
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            (self.rating_matrix_.item_ids[i], float(rm.denormalize(scores[i], user_id)))
            for i in top
        ]
