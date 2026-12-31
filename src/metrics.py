"""Post-hoc semantic evaluation. Labels are never passed to the reducer."""

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.pairwise import euclidean_distances

from .data_loader import sample_hash
from .distances import squared_norms, unit_distances_sq, unit_rows


def exact_neighbors(reference, ids, k, *, queries=None, tie_seed=42, legacy_tfidf=False):
    """Return reference indices in query order. Omit queries for leave-one-out."""
    n = reference.shape[0]
    exclude_self = queries is None
    if not 1 <= k <= n - int(exclude_self):
        raise ValueError("近鄰數超出可用範圍。")
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("參考向量與樣本 ID 未對齊或重複。")
    order = np.array(sorted(range(n), key=lambda i: sample_hash(tie_seed, ids[i])))
    if exclude_self:
        queries = reference
        inverse = np.argsort(order)
    unit_sparse = False
    # Only the original report used sklearn's row norms to rank sparse TF-IDF ties.
    if not legacy_tfidf and issparse(reference) and issparse(queries):
        reference = reference.astype(np.float64, copy=False)
        queries = queries.astype(np.float64, copy=False)
        right = squared_norms(reference)
        left = right if exclude_self else squared_norms(queries)
        unit_sparse = unit_rows(right) and unit_rows(left)
        right = right[order]
    reference = reference[order]
    result = np.empty((queries.shape[0], k), dtype=np.intp)
    for start in range(0, len(result), 128):
        end = min(start + 128, len(result))
        if unit_sparse:
            gram = (queries[start:end] @ reference.T).toarray()
            distances = unit_distances_sq(gram, left[start:end], right)
        else:
            distances = euclidean_distances(queries[start:end], reference, squared=True)
        if exclude_self:
            distances[np.arange(end - start), inverse[start:end]] = np.inf
        # Include all ties at the boundary before the stable sort by distance.
        cutoffs = np.partition(distances, k - 1, axis=1)[:, k - 1]
        for i, row in enumerate(distances):
            candidates = np.flatnonzero(row <= cutoffs[i])
            nearest = candidates[np.argsort(row[candidates], kind="stable")[:k]]
            result[start + i] = order[nearest]
    return result


def neighborhood_purity(x, ids, intents, neighbors, tie_seed=42, *, legacy_tfidf=False):
    if not neighbors or min(neighbors) < 1 or len(intents) != x.shape[0]:
        raise ValueError("近鄰數或標籤筆數有誤。")
    nearest = exact_neighbors(x, ids, max(neighbors), tie_seed=tie_seed, legacy_tfidf=legacy_tfidf)
    labels = np.asarray(intents)
    matches = labels[nearest] == labels[:, None]
    return {f"purity@{k}": float(matches[:, :k].mean()) for k in neighbors}


def agreement(labels, predicted):
    return {
        "nmi": float(normalized_mutual_info_score(labels, predicted)),
        "ari": float(adjusted_rand_score(labels, predicted)),
    }


def intent_centers(x, intents, domains):
    """Return mean vectors, sorted intent names and one domain per intent."""
    if x.shape[0] != len(intents) or len(intents) != len(domains):
        raise ValueError("向量和標籤未對齊。")
    names, first, group, counts = np.unique(
        intents, return_index=True, return_inverse=True, return_counts=True
    )
    # Each row of this sparse matrix computes one intent's mean.
    weights = csr_matrix((1.0 / counts[group], (group, np.arange(len(group)))))
    centers = weights @ x
    targets = np.asarray(domains)[first]
    if not np.array_equal(targets[group], domains):
        raise ValueError("同一意圖不能對應多個領域。")
    return centers, names, targets


def domain_alignment(x, intents, domains):
    """Cluster intent centroids into the number of domains present in this split."""
    centers, _, targets = intent_centers(x, intents, domains)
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
