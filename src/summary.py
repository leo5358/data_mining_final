"""Combine repeated TF-IDF runs and compare held-out split results."""

from math import isfinite
from statistics import mean, stdev

METHODS = {"svd": "Truncated SVD", "rp": "Gaussian random projection"}
THRESHOLD = 0.95


def describe(values):
    """A single observation has no sample standard deviation."""
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}


def summarize_method(runs, dimensions, original):
    """Choose the smallest passing dimension without assuming monotone retention."""
    baseline = original["purity@15"]
    by_dimension = {}
    passing = []
    for d in sorted(dimensions):
        scores = [run["scores"][str(d)] for run in runs]
        row = {name: describe([s[name] for s in scores]) for name in original}
        for name in ("domain_nmi", "domain_ari"):
            row[name]["delta"] = row[name]["mean"] - original[name]
        row["retention"] = None
        if baseline > 0:
            p = row["purity@15"]
            row["retention"] = {
                "mean": p["mean"] / baseline,
                "sd": p["sd"] / baseline if p["sd"] is not None else None,
            }
            if p["mean"] >= THRESHOLD * baseline:
                passing.append(d)
        by_dimension[str(d)] = row
    return {
        "by_dimension": by_dimension,
        "d95": min(passing, default=None),
        "status": "undefined" if not baseline else ("reached" if passing else "not_reached"),
    }


def summarize(reports, manifest, cfg):
    """Require complete, comparable runs before reporting a threshold."""
    seeds, dims = cfg["seeds"], cfg["dimensions"]
    for name, values in (("seeds", seeds), ("dimensions", dims)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} 不能為空或包含重複值。")
    if 15 not in cfg["neighbors"]:
        raise ValueError("計算 d95 需要在 neighbors 中設定 15。")

    expected = {
        "key": manifest["key"],
        "revision": manifest["revision"],
        "split": manifest["split"],
        "n": len(manifest["common_ids"]),
        "dimensions": dims,
        "neighbors": cfg["neighbors"],
        "status": "complete",
    }
    metrics = [f"purity@{k}" for k in cfg["neighbors"]] + ["domain_nmi", "domain_ari"]
    original = None
    for method in METHODS:
        for seed in seeds:
            label = f"{method}-{seed}"
            run = reports.get(label)
            if not isinstance(run, dict):
                raise ValueError(f"缺少 {label}，請使用 --run-missing 補跑。")
            for field, value in {**expected, "method": method, "seed": seed}.items():
                if run.get(field) != value:
                    raise ValueError(f"{label} 的 {field} 不符，請檢查或重跑該次實驗。")
            if not run.get("sklearn"):
                raise ValueError(f"{label} 缺少 scikit-learn 版本。")
            expected["sklearn"] = run["sklearn"]
            scores = run.get("scores", {})
            for dimension in ["original", *map(str, dims)]:
                row = scores.get(dimension) if isinstance(scores, dict) else None
                for metric in metrics:
                    value = row.get(metric) if isinstance(row, dict) else None
                    lower = -1 if metric == "domain_ari" else 0
                    if (
                        type(value) not in (int, float)
                        or not isfinite(value)
                        or not lower <= value <= 1
                    ):
                        raise ValueError(f"{label} 的 {dimension} 缺少有效的 {metric}。")
            baseline = {key: scores["original"][key] for key in metrics}
            if original is not None and baseline != original:
                raise ValueError(f"{label} 的原始基準與其他實驗不同。")
            original = baseline

    return {
        **expected,
        "seeds": seeds,
        "tfidf": manifest["tfidf"],
        "coverage": manifest["coverage"],
        "threshold": THRESHOLD,
        "original": original,
        "methods": {
            method: summarize_method([reports[f"{method}-{s}"] for s in seeds], dims, original)
            for method in METHODS
        },
    }


def summarize_held_out(splits, held_out):
    """Average changes from each split's own original space with equal split weights."""
    if not held_out or set(splits) != set(held_out):
        raise ValueError("跨領域彙整需要設定檔中所有留出組的結果。")
    first = next(iter(splits.values()))
    settings = {field: first[field] for field in (
        "revision", "tfidf", "sklearn", "dimensions", "neighbors", "seeds", "threshold"
    )}
    for split, report in splits.items():
        for field, value in settings.items():
            if report[field] != value:
                raise ValueError(f"{split} 的 {field} 與其他留出組不一致。")

    by_method = {}
    for method in METHODS:
        by_dimension = {}
        for dimension in map(str, sorted(settings["dimensions"])):
            rows = [report["methods"][method]["by_dimension"][dimension] for report in splits.values()]
            by_dimension[dimension] = {
                "retention": mean(row["retention"]["mean"] for row in rows)
                if all(row["retention"] is not None for row in rows) else None,
                "domain_nmi_delta": mean(row["domain_nmi"]["delta"] for row in rows),
                "domain_ari_delta": mean(row["domain_ari"]["delta"] for row in rows),
            }
        by_method[method] = by_dimension

    return {
        **settings,
        "held_out_domains": held_out,
        "splits": splits,
        "equal_weight_mean": {
            "coverage": mean(report["coverage"] for report in splits.values()),
            "by_method": by_method,
        },
    }
