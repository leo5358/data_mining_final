"""Reproduce the written report's P@15 experiment, separately from step 02's newer TF-IDF runs."""

import json
import os
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from math import isfinite
from multiprocessing import get_context
from statistics import mean

from _common import input_vectors, minilm_rows, options, prepared, write_json

from src.metrics import neighborhood_purity
from src.minilm import cached_embeddings
from src.reducers import UMAP_PACKAGES, UMAP_PARAMS, project
from src.summary import (
    METHODS, REPRESENTATIONS, THRESHOLD, method_seeds, run_label, summarize_method, validate_grid,
)

REPORT_DISTANCE = "sklearn-euclidean-v1"


def evaluate(args):
    """One process owns a complete representation/split and its resumable score file."""
    rep, split, cfg = args.representation, args.split, args.cfg
    meta, cache = prepared(args)
    train, common, metadata = input_vectors(args, meta, cache)
    settings = {
        "split": split, "key": meta["key"], "representation": rep, **metadata,
        "dimensions": cfg["dimensions"], "seeds": cfg["seeds"], "umap": UMAP_PARAMS,
        "versions": args.versions, "tfidf_distance": REPORT_DISTANCE, "k": 15,
    }
    path = args.output / "scores" / f"{rep}-{split}.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    scores = saved.get("scores", {}) if saved.get("settings") == settings else {}

    def measure(label, method=None, dimension=None, seed=None):
        previous = scores.get(label)
        if not isinstance(previous, (int, float)) or not 0 <= previous <= 1:
            vectors = common if method is None else project(train, common, method, dimension, seed)
            scores[label] = neighborhood_purity(
                vectors, meta["common_ids"], meta["intents"], [15],
                legacy_tfidf=(rep == "tfidf" and method is None),
            )["purity@15"]
            if not isfinite(scores[label]) or not 0 <= scores[label] <= 1:
                raise ValueError(f"Invalid P@15 in {path}: {label}")
            pending = path.with_suffix(".tmp")
            write_json(pending, {"settings": settings, "scores": scores})
            pending.replace(path)
            print(f"{rep} {split} {label} P@15={scores[label]:.4%}", flush=True)
        return {"purity@15": scores[label]}

    original = measure("original")
    methods = {}
    for method, seeds in method_seeds(rep, cfg["seeds"], include_umap=True).items():
        runs = []
        for seed in seeds:
            row = {}
            for d in cfg["dimensions"]:
                label = f"{run_label(method, seed)}/d{d}"
                row[str(d)] = measure(label, method, d, seed)
            runs.append({"scores": row})
        methods[method] = summarize_method(runs, cfg["dimensions"], original)
    # Present the rows and legends in the same order as the report.
    linear = "pca" if rep == "minilm" else "svd"
    methods = {name: methods[name] for name in (linear, "umap", "rp")}
    print(f"{rep} {split} complete ({len(scores) - 1} projections)", flush=True)
    return {"n": len(meta["common_ids"]), "original": original["purity@15"], "methods": methods}


def curves(splits, dimensions):
    """Average split-specific ratios, never absolute purities or pooled test rows."""
    def ratio(split, method, d):
        point = splits[split]["methods"][method]["by_dimension"][str(d)]
        return point["retention"]["mean"] if point["retention"] else None

    def average(values):
        return None if None in values else mean(values)

    groups = {"A": ["A"], "B": [s for s in splits if s != "A"]}
    return {
        group: {
            method: [average([ratio(s, method, d) for s in names]) for d in dimensions]
            for method in splits["A"]["methods"]
        }
        for group, names in groups.items()
    }


def export(summary, output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    dims = summary["dimensions"]
    results = summary["results"]
    splits = list(results["minilm"])
    dataset = "CLINC150" if summary["dataset"] == "clinc150" else "Synthetic demo"
    threshold = summary["threshold"]

    def percent(value):
        return "N/A" if value is None else f"{value:.2%}"

    lines = [f"# {dataset} 同意圖近鄰純度", "", "## 未降維的 P@15", "",
             "| 切分 | 評估句數 | MiniLM | TF-IDF |", "|---|---:|---:|---:|"]
    for split in splits:
        mini, tf = results["minilm"][split], results["tfidf"][split]
        lines.append(f"| {split} | {mini['n']} | {mini['original']:.2%} | {tf['original']:.2%} |")
    lines.extend(["", f"## 保留率達 {threshold:.0%} 的最小受測維度（d95）", "",
                  "「—」表示所有受測維度皆未達標。原始純度為零時無法判定，標為 N/A。", "",
                  "| 表示法 | 方法 | " + " | ".join(splits) + " |",
                  "|---|---|" + "---:|" * len(splits)])
    for rep, data in results.items():
        for method in data["A"]["methods"]:
            cells = [str(row["methods"][method]["d95"] or "—") if row["original"] else "N/A"
                     for row in data.values()]
            lines.append(f"| {REPRESENTATIONS[rep]} | {METHODS[method]} | " + " | ".join(cells) + " |")
    header = ["| 表示法 | 切分 | 方法 | " + " | ".join(map(str, dims)) + " |",
              "|---|---|---|" + "---:|" * len(dims)]
    lines.extend(["", "## P@15 保留率（B 為各留出組保留率的等權平均）", "", *header])
    fig = Figure(figsize=(11, 7), dpi=150, layout="constrained")
    fig.suptitle(f"{dataset} · P@15 retention (dashed line = {threshold:.0%})")
    axes = fig.subplots(2, 2, sharey=True)
    for row, (rep, groups) in enumerate(summary["curves"].items()):
        for col, (group, series) in enumerate(groups.items()):
            ax = axes[row, col]
            ax.set_title(f"{REPRESENTATIONS[rep]} · " + ("A" if group == "A" else "B mean"))
            ax.axhline(threshold, color="0.45", linestyle="--", linewidth=1)
            for method, values in series.items():
                label = METHODS[method]
                cells = " | ".join(map(percent, values))
                lines.append(f"| {REPRESENTATIONS[rep]} | {group} | {label} | {cells} |")
                color, marker = {"umap": ("#827294", "D"), "rp": ("#A47751", "s")}.get(
                    method, ("#416F73", "o"))
                ax.plot(dims, values, label=label, color=color, marker=marker, markersize=4)
            ax.set_xscale("log", base=2)
            ax.set_xticks(dims, labels=dims)
            ax.set_xlabel("Dimensions")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=3, fontsize=8,
                      frameon=False, columnspacing=1.3)
    # Set shared limits only after all four axes have contributed their maxima.
    axes[0, 0].set_ylim(bottom=0)
    fig.savefig(output / "retention.png")
    print("\n".join(lines))
    lines.extend(["", "![P@15 保留率曲線](retention.png)", "", "## 各維度實測 P@15", "", *header])
    for rep, data in results.items():
        for split, row in data.items():
            for method, item in row["methods"].items():
                points = item["by_dimension"]
                cells = " | ".join(percent(points[str(d)]["purity@15"]["mean"]) for d in dims)
                lines.append(f"| {REPRESENTATIONS[rep]} | {split} | {METHODS[method]} | {cells} |")
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = options(__doc__, stage="experiment")
    cfg = args.cfg
    validate_grid(cfg)
    splits = ["A", *cfg["splits"]["held_out"]]
    args.output = args.work_dir / "outputs" / args.mode / "experiment"
    args.versions = {name: version(name) for name in ("numpy", "scipy", "scikit-learn", *UMAP_PACKAGES)}
    jobs = int(os.environ.get("EXPERIMENT_JOBS", min(4, os.cpu_count() or 1)))
    if jobs < 1:
        raise SystemExit("EXPERIMENT_JOBS must be at least 1")
    # Download/encode once before workers read the same MiniLM cache.
    cached_embeddings(minilm_rows(args), cfg["dataset"]["revision"], cfg["minilm"],
                      args.embeddings / "minilm", args.data / "models/minilm")
    tasks = [Namespace(**vars(args), representation=rep, split=split)
             for split in splits for rep in ("minilm", "tfidf")]
    results = {"minilm": {}, "tfidf": {}}
    # Avoid forking the tokenizers and ONNX thread pools on the first Linux run.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        for task, result in zip(tasks, pool.map(evaluate, tasks), strict=True):
            results[task.representation][task.split] = result

    dims = sorted(cfg["dimensions"])
    summary = {
        "dataset": args.mode, "dimensions": dims, "threshold": THRESHOLD,
        "seeds": cfg["seeds"], "versions": args.versions, "tfidf_distance": REPORT_DISTANCE,
        "results": results, "curves": {rep: curves(data, dims) for rep, data in results.items()},
    }
    write_json(args.output / "summary.json", summary)
    export(summary, args.output)
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
