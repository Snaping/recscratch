"""
Similarity computation module for recommendation systems.

Provides vectorized similarity functions operating on scipy sparse matrices:
cosine, Pearson, Jaccard, and adjusted cosine similarities.
"""

import numpy as np
from scipy.sparse import csr_matrix, issparse
from typing import Optional


def _to_matrix(matrix, axis: str = "user") -> np.ndarray:
    """Convert sparse matrix to dense, transposing if axis='item'.

    Args:
        matrix: scipy sparse matrix or numpy array (n_users × n_items).
        axis: 'user' → rows are users; 'item' → rows are items (transpose).
    """
    if issparse(matrix):
        dense = matrix.toarray()
    else:
        dense = np.asarray(matrix, dtype=np.float64)
    if axis == "item":
        dense = dense.T
    return dense


def cosine_similarity(matrix, axis: str = "user") -> np.ndarray:
    """Compute pairwise cosine similarity.

    Args:
        matrix: Rating matrix (n_users × n_items), sparse or dense.
        axis: 'user' for user-user similarity, 'item' for item-item.

    Returns:
        Symmetric similarity matrix of shape (n, n) where n is the number
        of users or items depending on axis.
    """
    dense = _to_matrix(matrix, axis)
    # Normalize rows
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    norms[norms == 0] = 1  # avoid division by zero
    normalized = dense / norms
    return normalized @ normalized.T


def pearson_correlation(matrix, axis: str = "user") -> np.ndarray:
    """Compute pairwise Pearson correlation coefficient.

    Only considers co-rated items (non-zero in both rows) for each pair.

    Args:
        matrix: Rating matrix (n_users × n_items), sparse or dense.
        axis: 'user' for user-user, 'item' for item-item.

    Returns:
        Symmetric correlation matrix of shape (n, n).
    """
    dense = _to_matrix(matrix, axis)
    n = dense.shape[0]
    sim = np.zeros((n, n), dtype=np.float64)

    # Mean-center each row (only over non-zero entries)
    centered = np.zeros_like(dense)
    for i in range(n):
        mask = dense[i] != 0
        if mask.sum() > 0:
            mean_i = dense[i, mask].mean()
            centered[i, mask] = dense[i, mask] - mean_i

    # Compute Pearson only over co-rated items
    for i in range(n):
        sim[i, i] = 1.0
        for j in range(i + 1, n):
            # Co-rated mask: both non-zero
            co_mask = (dense[i] != 0) & (dense[j] != 0)
            if co_mask.sum() < 2:
                sim[i, j] = 0.0
                sim[j, i] = 0.0
                continue
            xi = centered[i, co_mask]
            xj = centered[j, co_mask]
            denom = np.sqrt(np.sum(xi ** 2) * np.sum(xj ** 2))
            if denom == 0:
                sim[i, j] = 0.0
            else:
                sim[i, j] = np.dot(xi, xj) / denom
            sim[j, i] = sim[i, j]

    return sim


def jaccard_similarity(matrix, axis: str = "user") -> np.ndarray:
    """Compute pairwise Jaccard similarity based on binary interactions.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Args:
        matrix: Rating matrix (n_users × n_items), sparse or dense.
        axis: 'user' for user-user, 'item' for item-item.

    Returns:
        Symmetric Jaccard similarity matrix of shape (n, n).
    """
    dense = _to_matrix(matrix, axis)
    binary = (dense != 0).astype(np.float64)

    # Intersection: both non-zero
    intersection = binary @ binary.T
    # Union: |A| + |B| - |A ∩ B|
    counts = binary.sum(axis=1)
    union = counts[:, None] + counts[None, :] - intersection

    # Avoid division by zero
    union[union == 0] = 1
    return intersection / union


def adjusted_cosine_similarity(matrix, axis: str = "item") -> np.ndarray:
    """Compute adjusted cosine similarity.

    Subtracts user (or item) mean before computing cosine, correcting for
    differences in rating scales across users/items.

    For axis='item': subtracts each user's mean rating from their ratings,
    then computes item-item cosine similarity.

    Args:
        matrix: Rating matrix (n_users × n_items), sparse or dense.
        axis: 'item' (default, most common usage) or 'user'.

    Returns:
        Symmetric similarity matrix.
    """
    if issparse(matrix):
        dense = matrix.toarray()
    else:
        dense = np.asarray(matrix, dtype=np.float64)

    if axis == "item":
        # Subtract user means (row-wise)
        for i in range(dense.shape[0]):
            mask = dense[i] != 0
            if mask.sum() > 0:
                dense[i, mask] -= dense[i, mask].mean()
        # Now compute item-item cosine on adjusted matrix
        adjusted = dense.T  # items × users
    else:
        # Subtract item means (column-wise)
        for j in range(dense.shape[1]):
            mask = dense[:, j] != 0
            if mask.sum() > 0:
                dense[mask, j] -= dense[mask, j].mean()
        adjusted = dense

    # Cosine on adjusted vectors (only over co-rated entries)
    n = adjusted.shape[0]
    sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        sim[i, i] = 1.0
        for j in range(i + 1, n):
            xi = adjusted[i]
            xj = adjusted[j]
            denom = np.sqrt(np.sum(xi ** 2) * np.sum(xj ** 2))
            if denom == 0:
                sim[i, j] = 0.0
            else:
                sim[i, j] = np.dot(xi, xj) / denom
            sim[j, i] = sim[i, j]

    return sim


# Convenience mapping for use with model classes
SIMILARITY_FUNCTIONS = {
    "cosine": cosine_similarity,
    "pearson": pearson_correlation,
    "jaccard": jaccard_similarity,
    "adjusted_cosine": adjusted_cosine_similarity,
}
