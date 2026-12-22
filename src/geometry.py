"""Evaluate fixed Setting C rows without refitting the projection."""

import numpy as np
from scipy.sparse import issparse
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from .data_loader import sample_hash


def geometry_indices(manifest):
    """Order both spaces by the P@k tie breaker before stable distance sorts."""
    common = manifest["common_ids"]
    index = {key: i for i, key in enumerate(common)}
    ids = manifest["geometry_ids"]
    if len(index) != len(common) or len(set(ids)) != len(ids) or not set(ids) <= index.keys():
        raise ValueError("C 子集或共同評估集的樣本 ID 重複或未對齊。")
    return np.array([index[key] for key in sorted(ids, key=lambda key: sample_hash(42, key))])


def _pair_distances(x):
    """Condensed Euclidean distances without densifying the TF-IDF features."""
    if not issparse(x):
        # Subtract coordinates directly, including for coincident nonzero rows.
        return pdist(x, metric="euclidean")

    x = x.astype(np.float64, copy=False)
    gram = (x @ x.T).toarray()
    norms_sq = gram.diagonal().copy()
    if np.allclose(norms_sq, 1, atol=1e-12, rtol=0):
        # All disjoint unit TF-IDF rows must tie at sqrt(2). Preserve exact
        # duplicates even when their common self-dot is just below one.
        coincident = (gram == norms_sq[:, None]) & (gram == norms_sq[None, :])
        distances_sq = 2 * (1 - gram)
        distances_sq[coincident] = 0
    else:
        distances_sq = (norms_sq[:, None] - gram) + (norms_sq[None, :] - gram)
    pairs = squareform(distances_sq, checks=False)
    return np.sqrt(np.maximum(pairs, 0))


def _distance_ranks(x, k):
    """One-based neighbor ranks and average pair ranks for Spearman's rho."""
    pairs = _pair_distances(x)
    if not np.isfinite(pairs).all():
        raise ValueError("距離含有非有限值。")
    distances = squareform(pairs)
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int32)
    np.put_along_axis(ranks, order, np.arange(1, len(order) + 1)[None, :], axis=1)
    nearest = order[:, :k].copy()
    del distances, order
    centered = rankdata(pairs, method="average")
    centered -= centered.mean()
    norm = np.linalg.norm(centered)
    return ranks, nearest, centered / norm if norm else None, pairs


class Geometry:
    """Cache original ranks and pair masks for one hash-ordered subset."""

    def __init__(self, original, intents, domains, k=15):
        n = original.shape[0]
        if not 1 <= k < n / 2:
            raise ValueError("幾何指標需要 1 ≤ k < C 子集筆數的一半。")
        if len(intents) != n or len(domains) != n:
            raise ValueError("C 子集標籤未對齊。")
        self.k = k
        self.scale = 2 / (n * k * (2 * n - 3 * k - 1))
        self.ranks, self.nearest, self.spearman, pairs = _distance_ranks(original, k)
        # Condensed masks have the same strict upper-triangle order as pairs.
        def different(labels):
            labels = np.asarray(labels)
            return squareform(labels[:, None] != labels[None, :], checks=False)

        self.cross = different(domains)
        self.within = ~self.cross & different(intents)
        self.original = self._scores(self.ranks, self.nearest, self.spearman, pairs)

    def _scores(self, ranks, nearest, spearman, pairs):
        def preservation(reference, candidates):
            positions = np.take_along_axis(reference, candidates, axis=1)
            penalty = np.maximum(positions - self.k, 0).sum()
            return float(1 - self.scale * penalty)

        rho = None
        if self.spearman is not None and spearman is not None:
            rho = float(np.clip(self.spearman @ spearman, -1, 1))
        within = pairs[self.within].mean() if self.within.any() else 0
        return {
            "trustworthiness": preservation(self.ranks, nearest),
            "continuity": preservation(ranks, self.nearest),
            "spearman": rho,
            "distance_ratio": float(pairs[self.cross].mean() / within)
            if within and self.cross.any() else None,
        }

    def evaluate(self, projected):
        if projected.shape[0] != len(self.ranks):
            raise ValueError("C 子集投影筆數不符。")
        return self._scores(*_distance_ranks(projected, self.k))
