"""Small CPU baselines. Fit only on Train and return aligned Test coordinates."""

from importlib.metadata import PackageNotFoundError, version

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection

UMAP_PARAMS = {
    "metric": "cosine",
    "output_metric": "euclidean",
    "n_neighbors": 15,
    "min_dist": 0.1,
    "n_jobs": 1,
}
UMAP_PACKAGES = ("umap-learn", "pynndescent", "numba", "llvmlite")


def umap_params(seed):
    return {**UMAP_PARAMS, "random_state": seed, "transform_seed": seed}


def umap_metadata(seed):
    try:
        runtime = {name: version(name) for name in UMAP_PACKAGES}
    except PackageNotFoundError as error:
        raise SystemExit("請先執行 python -m pip install -r requirements-umap.txt") from error
    return {"umap_params": umap_params(seed), "umap_runtime": runtime}


def make_reducer(train, method: str, dimension: int, seed: int | None):
    if not 1 <= dimension <= min(train.shape):
        raise ValueError(f"降維目標 {dimension} 超出訓練矩陣 {train.shape} 可用範圍。")
    if method == "umap":
        from umap import UMAP

        if seed is None or not 0 <= seed < 2**32:
            raise ValueError("UMAP 需要有效的隨機種子。")
        if train.shape[0] <= max(UMAP_PARAMS["n_neighbors"], dimension + 1):
            raise ValueError("訓練筆數不足以使用固定鄰居數或 UMAP 的 spectral 初始化。")
        # Pin the default layout used by umap-learn 0.6.1.
        reducer = UMAP(n_components=dimension, compatibility_layout=True, **umap_params(seed))
    elif method == "pca":
        # Avoid sklearn's automatic randomized solver on smaller training sets.
        reducer = PCA(n_components=dimension, svd_solver="full")
    else:
        reducers = {"svd": TruncatedSVD, "rp": GaussianRandomProjection}
        reducer = reducers[method](n_components=dimension, random_state=seed)
    return reducer


def transform_checked(reducer, common, dimension):
    projected = reducer.transform(common)
    if projected.shape != (common.shape[0], dimension) or not np.isfinite(projected).all():
        raise ValueError("投影維度異常或含有非有限值。")
    return projected


def project(train, common, method: str, dimension: int, seed: int | None):
    reducer = make_reducer(train, method, dimension, seed)
    reducer.fit(train)
    return transform_checked(reducer, common, dimension)
