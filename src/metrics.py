"""Post-hoc semantic evaluation. Labels are never passed to the reducer."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import euclidean_distances

from .data_loader import sample_hash


def neighborhood_purity(x, ids, intents, neighbors, tie_seed=42):
    """Exact P@k over Test only. Preorder by ID hash so ties are reproducible."""
    n = x.shape[0]
    if not neighbors or min(neighbors) < 1 or max(neighbors) >= n:
        raise ValueError("每個 k 須介於 1 和共同評估筆數減一之間。")
    if n != len(ids) or n != len(intents) or len(set(ids)) != n:
        raise ValueError("座標、樣本 ID 或標籤未對齊。")

    order = sorted(range(n), key=lambda i: sample_hash(tie_seed, ids[i]))
    x = x[order]
    labels = np.asarray(intents)[order]
    matches = np.zeros(max(neighbors), dtype=np.int64)
    # Bound memory for sparse TF-IDF and dense projections alike.
    for start in range(0, n, 128):
        end = min(start + 128, n)
        distances = euclidean_distances(x[start:end], x, squared=True)
        distances[np.arange(end - start), np.arange(start, end)] = np.inf
        nearest = np.argsort(distances, axis=1, kind="stable")[:, : max(neighbors)]
        matches += (labels[nearest] == labels[start:end, None]).sum(axis=0)
    return {f"purity@{k}": float(matches[:k].sum() / (n * k)) for k in neighbors}


def agreement(labels, predicted):
    return {
        "nmi": float(normalized_mutual_info_score(labels, predicted)),
        "ari": float(adjusted_rand_score(labels, predicted)),
    }


def domain_alignment(x, intents, domains):
    """Cluster intent centroids into the number of domains present in this split."""
    _, first, group, counts = np.unique(
        intents, return_index=True, return_inverse=True, return_counts=True
    )
    # Each row of this sparse matrix computes one intent's mean.
    weights = csr_matrix((1.0 / counts[group], (group, np.arange(len(group)))))
    centers = weights @ x
    targets = np.asarray(domains)[first]
    model = AgglomerativeClustering(
        n_clusters=len(set(targets)), metric="precomputed", linkage="average"
    )
    predicted = model.fit_predict(euclidean_distances(centers))
    return {f"domain_{key}": value for key, value in agreement(targets, predicted).items()}


def semantic_scores(x, ids, intents, domains, neighbors):
    scores = neighborhood_purity(x, ids, intents, neighbors)
    scores.update(domain_alignment(x, intents, domains))
    return scores


def label_silhouettes(x, intents, domains):
    """Evaluate the two true label partitions over the same full set of sentences."""
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score

    from .geometry import pair_distances

    distances = squareform(pair_distances(x))
    scores = {}
    for name, labels in (("intent", intents), ("domain", domains)):
        if len(labels) != x.shape[0]:
            raise ValueError("共同評估集與標籤筆數不符。")
        scores[name] = (
            float(silhouette_score(distances, labels, metric="precomputed"))
            if 1 < len(set(labels)) < len(labels) else None
        )
    return scores
