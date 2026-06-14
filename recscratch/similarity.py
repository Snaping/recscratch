"""Similarity measures for collaborative filtering.

Two flavours are provided so they can be used both by scalable models and for
teaching:

* **Matrix-level** functions take a :mod:`scipy.sparse` rating matrix
  (users x items) and an ``axis`` (``'user'`` for row/user similarity,
  ``'item'`` for column/item similarity) and return a dense ``(n, n)`` similarity
  matrix.
* **Pairwise** functions take two 1-D rating vectors (where ``0`` marks a missing
  rating) and return a single scalar similarity.

Everything is implemented from scratch with NumPy/SciPy (no scikit-learn
dependency) to keep the maths transparent.
"""

import numpy as np
from scipy.sparse import csr_matrix


# ----------------------------------------------------------------------
# internal helpers
# ----------------------------------------------------------------------
def _as_axis(matrix, axis):
    """Return the matrix oriented so that *rows* are the entities to compare."""
    M = csr_matrix(matrix, dtype=float)
    if axis == "user":
        return M
    if axis == "item":
        return M.T.tocsr()
    raise ValueError(f"axis must be 'user' or 'item', got {axis!r}")


def _l2_normalize_rows(M):
    """Return a copy of sparse ``M`` with each row scaled to unit L2 norm."""
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    # scale each row by inv[row]
    out = M.copy().tocsr()
    out.data = out.data * np.repeat(inv, np.diff(out.indptr))
    return out


def _row_means_over_observed(M):
    """Per-row mean computed over stored (nonzero) entries only."""
    sums = np.asarray(M.sum(axis=1)).ravel()
    counts = np.diff(M.indptr)
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def _mean_center_rows(M):
    """Subtract each row's observed-mean from its stored entries (keep sparsity)."""
    M = M.tocsr()
    means = _row_means_over_observed(M)
    out = M.copy()
    out.data = out.data - np.repeat(means, np.diff(M.indptr))
    return out


# ----------------------------------------------------------------------
# matrix-level similarities
# ----------------------------------------------------------------------
def cosine_similarity_matrix(matrix, axis="user"):
    """Cosine similarity between every pair of users (or items).

    Missing ratings are treated as ``0``. Returns a dense ``(n, n)`` array.
    """
    M = _as_axis(matrix, axis)
    Mn = _l2_normalize_rows(M)
    return (Mn @ Mn.T).toarray()


def pearson_similarity_matrix(matrix, axis="user"):
    """Pearson-correlation similarity (mean-centered cosine).

    Each row is centered by its mean over observed ratings before taking the
    cosine, which is the adjusted-cosine / Pearson formulation commonly used in
    collaborative filtering. Returns a dense ``(n, n)`` array.
    """
    M = _as_axis(matrix, axis)
    centered = _mean_center_rows(M)
    Mn = _l2_normalize_rows(centered)
    return (Mn @ Mn.T).toarray()


def jaccard_similarity_matrix(matrix, axis="user"):
    """Jaccard similarity over the *sets* of co-rated items (or co-rating users).

    Ratings are binarized (rated / not rated). Returns a dense ``(n, n)`` array.
    """
    M = _as_axis(matrix, axis)
    B = M.copy()
    B.data = np.ones_like(B.data)
    inter = (B @ B.T).toarray()
    sizes = np.diag(inter).copy()
    union = sizes[:, None] + sizes[None, :] - inter
    return np.divide(
        inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0
    )


# ----------------------------------------------------------------------
# pairwise (vector) similarities
# ----------------------------------------------------------------------
def cosine(u, v):
    """Cosine similarity of two rating vectors (``0`` = missing)."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.dot(u, v) / denom) if denom else 0.0


def pearson(u, v):
    """Pearson correlation over the items both vectors have rated.

    Mirrors classic user-based CF similarity: only co-rated coordinates are
    used, centered by their respective means. Returns ``0`` when fewer than two
    items are co-rated or a vector has zero variance.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    mask = (u != 0) & (v != 0)
    if mask.sum() < 2:
        return 0.0
    uu = u[mask] - u[mask].mean()
    vv = v[mask] - v[mask].mean()
    denom = np.linalg.norm(uu) * np.linalg.norm(vv)
    return float(np.dot(uu, vv) / denom) if denom else 0.0


def jaccard(a, b):
    """Jaccard similarity between the sets of rated coordinates of two vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    sa = set(np.nonzero(a)[0].tolist())
    sb = set(np.nonzero(b)[0].tolist())
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


#: registry so models can look a similarity up by name
MATRIX_SIMILARITIES = {
    "cosine": cosine_similarity_matrix,
    "pearson": pearson_similarity_matrix,
    "jaccard": jaccard_similarity_matrix,
}

PAIRWISE_SIMILARITIES = {
    "cosine": cosine,
    "pearson": pearson,
    "jaccard": jaccard,
}


def get_similarity_matrix(name, matrix, axis="user"):
    """Look up and compute a matrix-level similarity by name."""
    if name not in MATRIX_SIMILARITIES:
        raise ValueError(
            f"unknown similarity {name!r}; choices: {sorted(MATRIX_SIMILARITIES)}"
        )
    return MATRIX_SIMILARITIES[name](matrix, axis=axis)
