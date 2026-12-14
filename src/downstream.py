"""Sentence-level clustering, separate from the intent-centroid evaluation."""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .metrics import agreement


def cluster_intents(x, intents, seed: int, n_init: int):
    model = KMeans(n_clusters=len(set(intents)), random_state=seed, n_init=n_init)
    predicted = model.fit_predict(x)
    groups = len(set(predicted))
    score = float(silhouette_score(x, predicted)) if 1 < groups < len(intents) else None
    return {**agreement(intents, predicted), "silhouette": score, "clusters": groups}
