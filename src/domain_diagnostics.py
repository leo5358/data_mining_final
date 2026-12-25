"""Post-hoc checks of label granularity, linkage and cross-intent neighbours."""

import numpy as np
from scipy.sparse import issparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics.cluster import contingency_matrix
from sklearn.metrics.pairwise import euclidean_distances

from .metrics import agreement, exact_neighbors, intent_centers, neighborhood_purity

DENSE = ("minilm", "bge")
SETTINGS = ("tfidf", "minilm", "minilm-pca32", "bge", "bge-pca32")
LINKAGES = ("average", "ward")


def cluster_purity(labels, predicted):
    table = contingency_matrix(labels, predicted)
    return float(table.max(axis=0).sum() / table.sum())


def sentence_trials(x, intents, domains, seeds, n_init):
    """S1. Each partition is scored against both levels without a second fit."""
    labels = {"domain": domains, "intent": intents}
    trials = {}
    for target, y in labels.items():
        k = len(set(y))
        runs = []
        for seed in seeds:
            predicted = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(x)
            scores = {
                level: {**agreement(truth, predicted), "purity": cluster_purity(truth, predicted)}
                for level, truth in labels.items()
            }
            runs.append({"seed": seed, "sizes": np.bincount(predicted, minlength=k).tolist(),
                         "scores": scores})
        trials[target] = runs
    return trials


def center_clusters(centers, targets):
    """S2. Ward needs coordinates, whereas average uses the core distance matrix."""
    k = len(set(targets))
    average = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
    partitions = {
        "average": average.fit_predict(euclidean_distances(centers)),
        "ward": ward.fit_predict(centers.toarray() if issparse(centers) else centers),
    }
    return {name: {**agreement(targets, pred), "sizes": sorted(np.bincount(pred).tolist(), reverse=True)}
            for name, pred in partitions.items()}


def chance_rate(targets):
    """Probability of a domain match for a uniformly drawn ordered pair without replacement."""
    n = len(targets)
    _, counts = np.unique(targets, return_counts=True)
    return float(counts @ (counts - 1) / (n * (n - 1)))


def center_neighbors(centers, names, targets):
    """S3. Exactly one point per intent, so self-exclusion removes the entire intent."""
    indices = exact_neighbors(centers, names, 5, tie_seed=42)
    labels = np.asarray(targets)
    hits = labels[indices] == labels[:, None]
    return {"same@1": float(hits[:, 0].mean()), "same@5": float(hits.mean()),
            "chance": chance_rate(labels)}


def measure(x, manifest, cfg):
    intents, domains = manifest["intents"], manifest["domains"]
    centers, names, targets = intent_centers(x, intents, domains)
    purity = neighborhood_purity(x, manifest["common_ids"], intents, [15])
    result = {
        "intent_p15": purity["purity@15"],
        "clusters": center_clusters(centers, targets),
        "neighbors": center_neighbors(centers, names, targets),
    }
    if manifest["split"] == "A":
        result["kmeans"] = sentence_trials(x, intents, domains, cfg["seeds"], cfg["downstream"]["n_init"])
    return result


def _check_scores(scores, fields):
    for field in fields:
        value = scores.get(field)
        lower = -1 if field == "ari" else 0
        if type(value) not in (float, int) or not lower <= value <= 1:
            raise ValueError(f"{field} 缺漏或超出範圍。")


def _check_sizes(sizes, k, n):
    if len(sizes) != k or any(type(v) is not int or v <= 0 for v in sizes) or sum(sizes) != n:
        raise ValueError("群數、群大小或樣本總數不符。")


def _summarize_trials(trials, meta, seeds):
    from .summary import describe

    result = {}
    for target in ("domain", "intent"):
        runs = trials[target]
        if [r["seed"] for r in runs] != seeds:
            raise ValueError(f"KMeans {target} 種子不符。")
        k = len(set(meta[target + "s"]))
        for r in runs:
            _check_sizes(r["sizes"], k, len(meta["common_ids"]))
        result[target] = {"k": k}
        for level in ("domain", "intent"):
            fields = ("ari", "nmi", "purity")
            scores = [r["scores"][level] for r in runs]
            for row in scores:
                _check_scores(row, fields)
            result[target][level] = {f: describe([s[f] for s in scores]) for f in fields}
    return result


def _difference(after, before):
    return {metric: after[metric] - before[metric] for metric in ("nmi", "ari")}


def _summarize_centers(row, original, meta):
    names, first = np.unique(meta["intents"], return_index=True)
    targets = np.asarray(meta["domains"])[first]
    clusters = {}
    for method in LINKAGES:
        scores = row["clusters"][method]
        _check_scores(scores, ("ari", "nmi"))
        sizes = scores["sizes"]
        _check_sizes(sizes, len(set(targets)), len(names))
        clusters[method] = {**scores, "largest": max(sizes) / len(names), "singletons": sizes.count(1)}
    _check_scores(row, ["intent_p15"])
    neighbors = row["neighbors"]
    _check_scores(neighbors, ("same@1", "same@5", "chance"))
    if neighbors["chance"] != chance_rate(targets):
        raise ValueError("同領域隨機期望與標籤不符。")
    local = {**neighbors, "intent_p15": row["intent_p15"]}
    for k in (1, 5):
        local[f"above_chance@{k}"] = neighbors[f"same@{k}"] - neighbors["chance"]
    if original is not None:
        base = original["intent_p15"]
        local["retention"] = row["intent_p15"] / base if base else None
        for k in (1, 5):
            local[f"delta@{k}"] = neighbors[f"same@{k}"] - original["neighbors"][f"same@{k}"]
        for method in LINKAGES:
            clusters[method]["delta"] = _difference(clusters[method], original["clusters"][method])
    return {"clusters": clusters, "ward_minus_average": _difference(clusters["ward"], clusters["average"]),
            "local": local}


def summarize(report, cfg, manifests, rows):
    """Check completeness against the current inputs before computing any cross-split mean."""
    from statistics import mean

    from .minilm import embedding_key
    from .summary import validate_grid

    validate_grid(cfg)
    held_out = cfg["splits"]["held_out"]
    expected = {"A", *held_out}
    if report["status"] != "complete" or report["config"] != cfg:
        raise ValueError("實驗尚未完成或設定不符。")
    if not held_out or set(report["splits"]) != expected or set(manifests) != expected:
        raise ValueError("切分不完整。")
    for rep in DENSE:
        if report["embeddings"][rep]["key"] != embedding_key(rows, cfg["dataset"]["revision"], cfg[rep]):
            raise ValueError(f"{rep} 快取鍵不符。")

    s1, splits = {}, {}
    for name, meta in manifests.items():
        split = report["splits"][name]
        settings = split["settings"]
        if (meta["split"] != name or split["key"] != meta["key"] or split["n"] != len(meta["common_ids"])
                or set(settings) != set(SETTINGS)):
            raise ValueError(f"{name} 的索引、筆數或向量設定不符。")
        splits[name] = {}
        for label in SETTINGS:
            row = settings[label]
            if name == "A":
                s1[label] = _summarize_trials(row["kmeans"], meta, cfg["seeds"])
            original = settings[label.removesuffix("-pca32")] if label.endswith("-pca32") else None
            splits[name][label] = _summarize_centers(row, original, meta)

    averages = {}
    for label in SETTINGS:
        local = [splits[name][label]["local"] for name in held_out]
        averages[label] = {}
        for key in local[0]:
            values = [entry[key] for entry in local]
            averages[label][key] = mean(values) if None not in values else None
    return {"kmeans": s1, "splits": splits, "held_out_mean": averages}
