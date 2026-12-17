"""Build the train-only TF-IDF baseline and aligned evaluation subsets."""

import json
from collections import Counter
from hashlib import sha256

from numpy import diff
from sklearn.feature_extraction.text import TfidfVectorizer

from .data_loader import Sample, stratified_ids


def manifest_key(manifest):
    content = {key: value for key, value in manifest.items() if key not in ("key", "split", "splits")}
    return sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def prepare_tfidf(train: list[Sample], test: list[Sample], cfg: dict):
    options = dict(cfg["tfidf"])
    options["ngram_range"] = tuple(options["ngram_range"])
    vectorizer = TfidfVectorizer(**options)
    train_x = vectorizer.fit_transform(r.text for r in train)
    test_x = vectorizer.transform(r.text for r in test)
    keep = diff(test_x.indptr) > 0
    common = [row for row, ok in zip(test, keep, strict=True) if ok]
    zeros = [row for row, ok in zip(test, keep, strict=True) if not ok]
    common_ids = [r.id for r in common]
    splits = cfg["splits"]
    geometry = stratified_ids(
        test, set(common_ids), splits["geometry_per_intent"], splits["geometry_seed"]
    )
    counts = Counter(r.intent for r in zeros)
    manifest = {
        "revision": cfg["dataset"]["revision"],
        "tfidf": options,
        "train_ids": [r.id for r in train],
        "test_ids": [r.id for r in test],
        "common_ids": common_ids,
        "geometry_ids": sorted(geometry),
        "zero_ids": [r.id for r in zeros],
        "zero_by_intent": {r.intent: counts[r.intent] for r in test},
        "coverage": len(common) / len(test),
        # Labels are aligned with the rows of common.npz, never with all of Test.
        "intents": [r.intent for r in common],
        "domains": [r.domain for r in common],
    }
    manifest["key"] = manifest_key(manifest)
    return train_x, test_x[keep], manifest
