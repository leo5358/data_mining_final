"""Combine repeated reduction runs and compare held-out split results."""

from math import isfinite
from statistics import mean, stdev

from .distances import TFIDF_DISTANCE
from .reducers import UMAP_PACKAGES, UMAP_PARAMS, umap_params

REPRESENTATIONS = {"tfidf": "TF-IDF", "minilm": "MiniLM"}
METHODS = {"svd": "Truncated SVD", "rp": "Gaussian random projection", "pca": "PCA", "umap": "UMAP"}
COMPARISONS = {"tfidf": ("svd", "rp"), "minilm": ("pca", "rp")}
THRESHOLD = 0.95


def run_label(method, seed):
    return method if seed is None else f"{method}-{seed}"


def method_seeds(representation, seeds, include_umap=False):
    plan = {m: [None] if m == "pca" else seeds for m in COMPARISONS[representation]}
    if include_umap:
        plan["umap"] = seeds
    return plan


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
        for name in original.keys() & {"domain_nmi", "domain_ari"}:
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


def run_settings(manifest, cfg, representation):
    settings = {
        "key": manifest["key"],
        "revision": manifest["revision"],
        "split": manifest["split"],
        "n": len(manifest["common_ids"]),
        "dimensions": cfg["dimensions"],
        "neighbors": cfg["neighbors"],
        "status": "complete",
        "representation": representation,
    }
    if representation == "minilm":
        settings["minilm"] = cfg["minilm"]
    else:
        settings["tfidf_distance"] = TFIDF_DISTANCE
    return settings


def validate_run(run, expected, method, seed):
    label = run_label(method, seed)
    if run is None:
        raise ValueError(f"缺少 {label}，請使用 --run-missing 補跑。")
    if not isinstance(run, dict) or not run:
        raise ValueError(f"{label} 的實驗紀錄格式錯誤。")
    # Older TF-IDF runs predate the representation field.
    actual = {"representation": "tfidf", **run}
    for field, value in {**expected, "method": method, "seed": seed}.items():
        if field == "umap_runtime" and method != "umap":
            continue
        if field not in actual or actual[field] != value:
            raise ValueError(f"{label} 的 {field} 不符，請檢查或重跑該次實驗。")
    if not run.get("sklearn"):
        raise ValueError(f"{label} 缺少 scikit-learn 版本。")
    metadata = {"sklearn": run["sklearn"]}
    if method == "umap":
        if run.get("umap_params") != umap_params(seed):
            raise ValueError(f"{label} 的 umap_params 不符，請重跑該次實驗。")
        runtime = run.get("umap_runtime")
        if not isinstance(runtime, dict) or not all(
            isinstance(runtime.get(k), str) and runtime[k] for k in UMAP_PACKAGES
        ):
            raise ValueError(f"{label} 缺少 umap_runtime 版本資料。")
        metadata["umap_runtime"] = runtime
    if expected["representation"] == "minilm":
        runtime = run.get("embedding_runtime")
        if not run.get("embedding_key") or not isinstance(runtime, dict) or not all(
            runtime.get(k) for k in ("onnxruntime", "tokenizers")
        ):
            raise ValueError(f"{label} 缺少 MiniLM 快取鍵或版本資料。")
        metadata.update(embedding_key=run["embedding_key"], embedding_runtime=runtime)
    return metadata


def validate_grid(cfg):
    seeds, dims = cfg["seeds"], cfg["dimensions"]
    for name, values in (("seeds", seeds), ("dimensions", dims)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} 不能為空或包含重複值。")
    if any(type(d) is not int or d < 1 for d in dims):
        raise ValueError("dimensions 必須是正整數。")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("seeds 必須是有效的隨機種子。")


def summarize(reports, manifest, cfg, representation="tfidf", *, include_umap=False):
    """Require complete, comparable runs before reporting a threshold."""
    validate_grid(cfg)
    seeds, dims = cfg["seeds"], cfg["dimensions"]
    if 15 not in cfg["neighbors"]:
        raise ValueError("計算 d95 需要在 neighbors 中設定 15。")
    expected = run_settings(manifest, cfg, representation)
    metrics = [f"purity@{k}" for k in cfg["neighbors"]] + ["domain_nmi", "domain_ari"]
    original = None
    plan = method_seeds(representation, seeds, include_umap)
    for method, runs in plan.items():
        for seed in runs:
            label = run_label(method, seed)
            run = reports.get(label)
            expected.update(validate_run(run, expected, method, seed))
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

    if include_umap:
        expected["umap_params"] = UMAP_PARAMS
    return {
        **expected,
        "seeds": seeds,
        "tfidf": manifest["tfidf"],
        "coverage": manifest["coverage"],
        "threshold": THRESHOLD,
        "original": original,
        "methods": {
            method: summarize_method([reports[run_label(method, s)] for s in runs], dims, original)
            for method, runs in plan.items()
        },
    }


def _held_out_settings(splits, held_out, *extra):
    """Check shared settings without requiring equal sample counts or baselines."""
    if not held_out or set(splits) != set(held_out):
        raise ValueError("跨領域彙整需要設定檔中所有留出組的結果。")
    first = next(iter(splits.values()))
    fields = [
        "revision", "tfidf", "sklearn", "dimensions", "neighbors", "seeds", "representation", *extra
    ]
    if first["representation"] == "minilm":
        fields.extend(["minilm", "embedding_key", "embedding_runtime"])
    if "umap" in first["methods"]:
        fields.extend(["umap_params", "umap_runtime"])
    settings = {field: first[field] for field in fields}
    if first["representation"] == "tfidf":
        settings["tfidf_distance"] = TFIDF_DISTANCE
    for split, report in splits.items():
        if report["methods"].keys() != first["methods"].keys():
            raise ValueError(f"{split} 的降維方法與其他留出組不一致。")
        if report.get("split") != split or report.get("status") != "complete":
            raise ValueError(f"{split} 的切分或完成狀態不符。")
        for field, value in settings.items():
            if report.get(field) != value:
                raise ValueError(f"{split} 的 {field} 與其他留出組不一致。")
    return settings


def summarize_held_out(splits, held_out):
    """Average changes from each split's own original space with equal split weights."""
    settings = _held_out_settings(splits, held_out, "threshold")
    first = next(iter(splits.values()))

    by_method = {}
    for method in first["methods"]:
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


def summarize_held_out_geometry(splits, held_out):
    """Average within each split first, then give each held-out group one vote."""
    settings = _held_out_settings(splits, held_out, "k")
    first = next(iter(splits.values()))

    def complete_mean(values):
        return mean(values) if None not in values else None

    original = {
        metric: complete_mean([s["original"][metric] for s in splits.values()])
        for metric in first["original"]
    }
    by_method = {}
    for method in first["methods"]:
        by_dimension = {}
        for d in map(str, sorted(settings["dimensions"])):
            rows = [s["methods"][method]["by_dimension"][d] for s in splits.values()]
            by_dimension[d] = {
                metric: complete_mean([row[metric]["mean"] if row[metric] is not None else None
                                       for row in rows])
                for metric in original
            }
        by_method[method] = by_dimension
    return {
        **settings,
        "held_out_domains": held_out,
        "splits": splits,
        "equal_weight_mean": {"original": original, "by_method": by_method},
    }
