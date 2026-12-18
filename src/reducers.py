"""Small CPU baselines. Fit only on Train and return aligned Test coordinates."""

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection


def project(train, common, method: str, dimension: int, seed: int | None):
    if not 1 <= dimension <= min(train.shape):
        raise ValueError(f"降維目標 {dimension} 超出訓練矩陣 {train.shape} 可用範圍。")
    if method == "pca":
        # Avoid sklearn's automatic randomized solver on smaller training sets.
        reducer = PCA(n_components=dimension, svd_solver="full")
    else:
        reducers = {"svd": TruncatedSVD, "rp": GaussianRandomProjection}
        reducer = reducers[method](n_components=dimension, random_state=seed)
    reducer.fit(train)
    projected = reducer.transform(common)
    if projected.shape != (common.shape[0], dimension) or not np.isfinite(projected).all():
        raise ValueError("投影維度異常或含有非有限值。")
    return projected
