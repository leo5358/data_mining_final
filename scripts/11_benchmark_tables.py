"""從完成的 benchmark.json 重建 RQ3 表格，無需重跑計時。"""

import argparse
import json
from pathlib import Path

from _common import REPRESENTATIONS

from src.downstream import aggregate
from src.summary import method_seeds, validate_grid


def table(title, summaries, columns):
    lines = [
        f"### {title}", "",
        "| 方法 | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, summary in summaries.items():
        cells = []
        for key, scale, digits in columns.values():
            value = summary.get(key)
            if value is None:
                cells.append("—")
                continue
            cell = f"{value['mean'] * scale:.{digits}f}"
            if value["sd"] is not None and key != "bytes":
                cell += f" ± {value['sd'] * scale:.{digits}f}"
            cells.append(cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def checked_summaries(report):
    if report["status"] != "complete" or report["split"] != "A":
        raise ValueError("需要已完成的 A 組實驗。")
    validate_grid(report)
    rep = report["representation"]
    seeds = report["seeds"]
    plan = method_seeds(rep, seeds, "umap_params" in report)
    summaries = {}
    for method, states in {"original": [None], **plan}.items():
        for dimension in [None] if method == "original" else report["dimensions"]:
            key = method if dimension is None else f"{method}-{dimension}"
            runs = report["results"][key]["runs"]
            if [run["seed"] for run in runs] != states:
                raise ValueError(f"{key} 的降維種子不符。")
            for run in runs:
                expected = seeds if run["seed"] is None else [run["seed"]]
                if set(run["clustering"]) != set(map(str, expected)):
                    raise ValueError(f"{key} 的分群種子不符。")
            summary = aggregate(runs)
            if report["results"][key]["summary"] != summary:
                raise ValueError(f"{key} 的彙整數據不符。")
            summaries[key.upper() if dimension else "原始"] = summary

    return summaries


def render(report, summaries):
    quality = {
        "P@15 (%)": ("purity@15", 100, 2),
        **{f"分類@{k} (%)": (f"accuracy@{k}", 100, 2) for k in report["neighbors"]},
        "NMI": ("nmi", 1, 4), "ARI": ("ari", 1, 4), "Silhouette": ("silhouette", 1, 4),
    }
    cost = {
        "擬合 (ms)": ("fit_s", 1000, 2), "投影 (ms)": ("transform_s", 1000, 2),
        "KMeans (ms)": ("cluster_s", 1000, 2), "查詢 (ms)": ("query_s", 1000, 2),
        "儲存 (MiB)": ("bytes", 1 / 2**20, 3),
    }
    name = REPRESENTATIONS[report["representation"]]
    return table(f"{name} 品質", summaries, quality) + "\n\n" + table(f"{name} 成本", summaries, cost)


def plot(report, summaries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {"原始": "#394759", "PCA": "#137d78", "SVD": "#137d78",
               "RP": "#bd661f", "UMAP": "#6151a6"}
    names = ["Original" if name == "原始" else name for name in summaries]
    colors = [palette[name.split("-")[0]] for name in summaries]
    figure, axes = plt.subplots(1, 4, figsize=(12, 5), sharey=True, layout="constrained")
    columns = [("ari", "KMeans ARI", 1, 3), ("cluster_s", "KMeans (ms)", 1000, 1),
               ("query_s", "15-NN query (ms)", 1000, 1), ("bytes", "Storage (MiB)", 1 / 2**20, 2)]
    for ax, (field, title, scale, digits) in zip(axes, columns, strict=True):
        values = [row[field]["mean"] * scale for row in summaries.values()]
        bars = ax.barh(names, values, color=colors, height=0.68)
        ax.bar_label(bars, fmt=f"%.{digits}f", padding=4, fontsize=9)
        ax.set_title(title, fontsize=11, loc="left")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelbottom=False)
        ax.margins(x=0.36, y=0.03)
        ax.axvline(0, color="#c3ccd3", linewidth=0.8)
    axes[0].invert_yaxis()
    name = REPRESENTATIONS[report["representation"]]
    figure.suptitle(f"{name}   /   Setting A   /   {report['n']:,} test sentences", fontsize=14)
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="第 10 步輸出的 benchmark.json")
    parser.add_argument("--figure", type=Path, help="另存分群品質與成本比較圖")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    summaries = checked_summaries(report)
    if report["representation"] == "tfidf" and "tfidf_distance" not in report:
        print("此表為舊版 TF-IDF 距離規則的歷史紀錄。")
    print(render(report, summaries))
    if args.figure:
        plot(report, summaries, args.figure)
