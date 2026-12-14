"""Small CPU baselines. Fit only on Train and return aligned Test coordinates."""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection


def project(train, common, method: str, dimension: int, seed: int):
    if not 1 <= dimension <= min(train.shape):
        raise ValueError(f"降維目標 {dimension} 超出訓練矩陣 {train.shape} 可用範圍。")
    reducers = {"svd": TruncatedSVD, "rp": GaussianRandomProjection}
    reducer = reducers[method](n_components=dimension, random_state=seed)
    reducer.fit(train)
    projected = reducer.transform(common)
    if projected.shape != (common.shape[0], dimension) or not np.isfinite(projected).all():
        raise ValueError("投影維度異常或含有非有限值。")
    return projected
