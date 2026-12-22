"""核對兩種向量的完整實驗，重建延伸比較表和保留率圖。"""

from statistics import mean

from _common import minilm_rows, options, prepared, read_json, write_json
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.extensions import checked_curves
from src.summary import THRESHOLD

NAMES = {"minilm": "MiniLM", "bge": "BGE"}
METHODS = {"pca": "PCA", "whiten": "Whitened PCA", "inner_pca": "Inner PCA", "ae": "AE"}
COLORS = {"pca": "#12665e", "whiten": "#c26516", "inner_pca": "#60728b", "ae": "#643ac0"}


def averages(curves, held_out, dims):
    result = {}
    for method in curves["A"]:
        result[method] = {}
        for d in map(str, dims):
            rows = [curves[s][method]["by_dimension"][d] for s in held_out]
            result[method][d] = {
                "retention": mean(r["retention"]["mean"] for r in rows)
                if all(r["retention"] is not None for r in rows) else None,
                **{metric + "_delta": mean(r[metric]["delta"] for r in rows)
                   for metric in ("domain_nmi", "domain_ari")},
            }
    return result


def format_percent(value):
    return "—" if value is None else f"{value * 100:.2f}"


def tables(results, dims):
    lines = [
        "### 各切分的原始 P@15 與 d₉₅", "",
        "| 表示 | 切分 | 原始 P@15 (%) | PCA | 白化 PCA | 內層 PCA | AE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rep, result in results.items():
        for name, methods in result["curves"].items():
            base = format_percent(result["original"][name]["purity@15"])
            values = []
            for method in METHODS:
                if method not in methods:
                    values.append("—")
                else:
                    row = methods[method]
                    values.append(str(row["d95"] or {"not_reached": "未達", "undefined": "無法計算"}[row["status"]]))
            lines.append(f"| {NAMES[rep]} | {name} | {base} | " + " | ".join(values) + " |")

    lines.extend(["", "### 各維度的 P@15 保留率 (%)", "",
                  "| 表示 | 切分 | 方法 | " + " | ".join(map(str, dims)) + " |",
                  "|---|---|---|" + "---:|" * len(dims)])
    for rep, result in results.items():
        for split in ("A", "B"):
            for method in result["curves"]["A"]:
                row = retention(result, split, method, dims)
                values = " | ".join(format_percent(v) for v in row)
                lines.append(f"| {NAMES[rep]} | {split} | {METHODS[method]} | {values} |")
    if 32 in dims:
        lines.extend(["", "### MiniLM 在 32 維的逐組比較", "",
                      "| 切分 | 內層 PCA 保留率 (%) | AE 保留率 (%) | 內層 PCA ΔNMI | AE ΔNMI | 內層 PCA ΔARI | AE ΔARI |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for split, methods in results["minilm"]["curves"].items():
            pca, ae = (methods[m]["by_dimension"]["32"] for m in ("inner_pca", "ae"))
            p = pca["retention"]
            a = ae["retention"]
            pv = format_percent(p["mean"]) if p else "—"
            av = format_percent(a["mean"]) if a else "—"
            if a and a["sd"] is not None:
                av += " ± " + format_percent(a["sd"])
            deltas = " | ".join(f"{row[metric]['delta']:+.4f}" for metric in
                                ("domain_nmi", "domain_ari") for row in (pca, ae))
            lines.append(f"| {split} | {pv} | {av} | {deltas} |")
    return "\n".join(lines) + "\n"


def retention(result, split, method, dims):
    if split == "B":
        return [result["held_out_mean"][method][str(d)]["retention"] for d in dims]
    row = result["curves"]["A"][method]["by_dimension"]
    return [None if row[str(d)]["retention"] is None else row[str(d)]["retention"]["mean"] for d in dims]


def plot(results, dims, path):
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for i, (rep, result) in enumerate(results.items()):
        for j, split in enumerate(("A", "B")):
            ax = axes[i, j]
            group = "Setting A" if split == "A" else "Held-out domains (equal mean)"
            ax.set_title(f"{NAMES[rep]}  /  {group}", loc="left", fontsize=11)
            ax.axhline(THRESHOLD, color="#757575", ls=":", lw=1.5, label="95% target")
            for method in result["curves"]["A"]:
                ax.plot(range(len(dims)), retention(result, split, method, dims),
                        color=COLORS[method], label=METHODS[method],
                        linestyle="--" if method == "inner_pca" else "-",
                        marker="o" if method != "inner_pca" else "x", markersize=4)
            ax.set_xticks(range(len(dims)), dims)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["right", "top"]].set_visible(False)
            if i == 1:
                ax.set_xlabel("Dimensions")
    axes[0, 0].set_ylim(bottom=0)
    fig.supylabel("P@15 retention")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.savefig(path, dpi=160)


def main():
    args = options(__doc__, stage="extension_report")
    cfg = args.cfg
    dims = sorted(cfg["dimensions"])
    held_out = cfg["splits"]["held_out"]
    names = ["A", *held_out]
    manifests = {name: prepared(args, name)[0] for name in names}
    rows = minilm_rows(args)
    root = args.work_dir / "outputs" / args.mode / "extensions"
    results = {}
    for rep in NAMES:
        report = read_json(root / f"{rep}.json", "12_extensions.py")
        curves = checked_curves(report, rep, cfg, manifests, rows)
        results[rep] = {
            "embedding_key": report["embedding_key"],
            "original": {name: split["original"] for name, split in report["splits"].items()},
            "curves": curves, "held_out_mean": averages(curves, held_out, dims),
        }
    write_json(root / "summary.json", {
        "config": cfg, "keys": {s: m["key"] for s, m in manifests.items()},
        "threshold": THRESHOLD, "results": results,
    })
    (root / "tables.md").write_text(tables(results, dims), encoding="utf-8")
    plot(results, dims, root / "retention.png")
    print(root)


if __name__ == "__main__":
    main()
