"""Blockwise squared Euclidean distance for sparse unit vectors."""

import numpy as np
from sklearn.utils.extmath import row_norms

TFIDF_DISTANCE = "sparse-unit-v2"


def squared_norms(x):
    return row_norms(x, squared=True)


def unit_rows(norms):
    return np.allclose(norms, 1, atol=1e-12, rtol=0)


def unit_distances_sq(gram, left, right):
    # Rounding of row norms must not order disjoint unit vectors. Retain
    # exact zero distances for identical rows whose dot product is below 1.
    coincident = (gram == left[:, None]) & (gram == right[None, :])
    distances = 2 * (1 - gram)
    distances[coincident] = 0
    return np.maximum(distances, 0, out=distances)
