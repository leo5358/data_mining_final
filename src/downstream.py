"""Setting A clustering, exact retrieval, and supervised reference evaluation."""

from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import issparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .metrics import agreement, exact_neighbors
from .reducers import make_reducer, transform_checked
from .summary import describe


def cluster_scores(x, intents, predicted):
    groups = len(set(predicted))
    score = float(silhouette_score(x, predicted)) if 1 < groups < len(intents) else None
    return {**agreement(intents, predicted), "silhouette": score, "clusters": groups}


def cluster_intents(x, intents, seed: int, n_init: int):
    model = KMeans(n_clusters=len(set(intents)), random_state=seed, n_init=n_init)
    return cluster_scores(x, intents, model.fit_predict(x))


def storage_bytes(x):
    if issparse(x):
        return x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    return x.nbytes


def classification_scores(train, common, train_ids, train_labels, intents, neighbors):
    if len(train_labels) != train.shape[0] or len(intents) != common.shape[0]:
        raise ValueError("分類標籤與向量未對齊。")
    if not neighbors or min(neighbors) < 1:
        raise ValueError("分類需要正整數近鄰數。")
    indices = exact_neighbors(train, train_ids, max(neighbors), queries=common)
    ranked = np.asarray(train_labels)[indices]
    scores = {}
    for k in neighbors:
        # Counter preserves first occurrence on tied counts, hence nearest wins.
        predictions = [Counter(row[:k]).most_common(1)[0][0] for row in ranked]
        scores[f"accuracy@{k}"] = float(np.mean(np.asarray(predictions) == intents))
    return scores


def timed(operation):
    """One untimed warm-up, then three independent wall-clock measurements."""
    operation()
    durations = []
    for _ in range(3):
        start = perf_counter()
        result = operation()
        durations.append(perf_counter() - start)
    return result, median(durations)


def benchmark(train, common, meta, train_labels, cfg, method, dimension, seed):
    """Benchmark one mapping. Deterministic coordinates support all KMeans seeds."""
    scores = {}
    if method != "original":
        def fit():
            reducer = make_reducer(train, method, dimension, seed)
            reducer.fit(train)
            return reducer

        model, scores["fit_s"] = timed(fit)
        common, scores["transform_s"] = timed(lambda: transform_checked(model, common, dimension))
        train = transform_checked(model, train, dimension)

    ids, intents = meta["common_ids"], meta["intents"]
    nearest, scores["query_s"] = timed(lambda: exact_neighbors(common, ids, 15))
    labels = np.asarray(intents)
    scores["purity@15"] = float(np.mean(labels[nearest] == labels[:, None]))
    scores["bytes"] = storage_bytes(common)
    scores.update(classification_scores(
        train, common, meta["train_ids"], train_labels, intents, cfg["neighbors"]
    ))

    clusters = {}
    for state in cfg["seeds"] if seed is None else [seed]:
        def cluster(state=state):
            model = KMeans(n_clusters=len(set(intents)), random_state=state,
                           n_init=cfg["downstream"]["n_init"])
            return model.fit_predict(common)

        predicted, seconds = timed(cluster)
        clusters[str(state)] = {
            **cluster_scores(common, intents, predicted), "cluster_s": seconds
        }
    return {"seed": seed, "scores": scores, "clustering": clusters}


def aggregate(runs):
    """Report variation over mappings and over KMeans trials separately."""
    result = {}
    for rows in ([run["scores"] for run in runs],
                 [row for run in runs for row in run["clustering"].values()]):
        for key in rows[0]:
            values = [row[key] for row in rows]
            result[key] = describe(values) if None not in values else None
    return result
