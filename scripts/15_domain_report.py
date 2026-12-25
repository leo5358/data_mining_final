"""驗證 S1–S3 逐次結果，輸出補充實驗完整表格及圖。"""

from _common import minilm_rows, options, prepared, read_json, write_json
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.domain_diagnostics import DENSE, LINKAGES, summarize

NAMES = {"tfidf": "TF-IDF", "minilm": "MiniLM", "minilm-pca32": "MiniLM PCA32",
         "bge": "BGE", "bge-pca32": "BGE PCA32"}
COLORS = ("#006d73", "#bd501f")


def tables(summary):
    lines = []

    def header(title, columns):
        lines.extend([f"### {title}", "", "| " + " | ".join(columns) + " |",
                      "|---|" + "---:|" * (len(columns) - 1)])

    def add(*cells):
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    header("S1　逐句 KMeans 的交叉評分", ["向量", "群數", "評分標籤", "ARI", "NMI", "群集純度"])
    for label, trials in summary["kmeans"].items():
        for partition in trials.values():
            for level in ("domain", "intent"):
                cells = []
                for metric in ("ari", "nmi", "purity"):
                    score = partition[level][metric]
                    sd = "" if score["sd"] is None else f" ± {score['sd']:.4f}"
                    cells.append(f"{score['mean']:.4f}" + sd)
                add(NAMES[label], partition["k"], level.title(), *cells)
    lines.append("")

    header("S2　意圖中心的領域分群", ["切分", "向量", "連結", "NMI", "ARI", "最大群 (%)",
                                        "單中心群數", "各群中心數"])
    for split, settings in summary["splits"].items():
        for label, row in settings.items():
            for method in LINKAGES:
                c = row["clusters"][method]
                add(split, NAMES[label], method, f"{c['nmi']:.4f}", f"{c['ari']:.4f}",
                    f"{100*c['largest']:.2f}", c["singletons"], ", ".join(map(str, c["sizes"])))
    lines.append("")

    header("S2　連結方式與壓縮的配對差值",
           ["切分", "向量", "Ward − 平均", "平均連結 PCA − 原始", "Ward PCA − 原始"])
    def pair(delta):
        return f"{delta['nmi']:+.4f} / {delta['ari']:+.4f}" if delta else "—"

    for split, settings in summary["splits"].items():
        for label, row in settings.items():
            add(split, NAMES[label], pair(row["ward_minus_average"]),
                *(pair(row["clusters"][method].get("delta")) for method in LINKAGES))
    lines.append("")

    header("S3　跨意圖的同領域近鄰與逐句同意圖近鄰",
           ["切分", "向量", "隨機", "同域@1", "超出隨機@1", "Δ@1", "同域@5", "超出隨機@5",
            "Δ@5", "P@15", "保留率"])
    def pct(x):
        return "—" if x is None else f"{x*100:.2f}"

    local = {s: {k: v["local"] for k, v in rows.items()} for s, rows in summary["splits"].items()}
    local["B 平均"] = summary["held_out_mean"]
    for split, settings in local.items():
        for label, row in settings.items():
            add(split, NAMES[label], *(pct(row.get(key)) for key in (
                "chance", "same@1", "above_chance@1", "delta@1", "same@5", "above_chance@5",
                "delta@5", "intent_p15", "retention")))
    return "\n".join(lines) + "\n"


def paired_plot(path, title, panels, labels, legend):
    """Each row connects two measurements on the same inputs."""
    fig = Figure(figsize=(11, 2 + 0.47 * len(labels)), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, (subtitle, pairs, baselines) in zip(axes, panels, strict=True):
        for y, (a, b) in enumerate(pairs):
            ax.plot([a, b], [y, y], color="#9baeb9", lw=2, zorder=1)
            for i, value in enumerate((a, b)):
                ax.scatter(value, y, s=55, marker=("o", "D")[i], color=COLORS[i],
                           edgecolors="white", linewidth=0.8, label=legend[i] if not y else None)
            if baselines is not None:
                ax.scatter(baselines[y], y, color="#535e69", marker="|", s=140,
                           linewidth=2, label="Random expectation" if not y else None)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(-0.025, 1.025)
        ax.set_title(subtitle, loc="left", fontsize=12)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        if subtitle != "Domain NMI":
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(title, fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(path, dpi=160)


def plots(root, splits):
    labels, nmi, largest = [], [], []
    for split, settings in splits.items():
        for name, title in (("minilm", "Original"), ("minilm-pca32", "PCA 32")):
            labels.append(f"{split}   {title}")
            groups = settings[name]["clusters"]
            nmi.append([groups[m]["nmi"] for m in LINKAGES])
            largest.append([groups[m]["largest"] for m in LINKAGES])
    paired_plot(root / "linkage.png", "MiniLM   /   Clustering the same intent centers",
                [("Domain NMI", nmi, None), ("Share in largest cluster", largest, None)],
                labels, ("Average", "Ward"))
    panels = []
    for rep in DENSE:
        pairs = [[rows[key]["local"]["same@5"] for key in (rep, rep + "-pca32")]
                 for rows in splits.values()]
        baseline = [rows[rep]["local"]["chance"] for rows in splits.values()]
        panels.append((NAMES[rep], pairs, baseline))
    paired_plot(root / "neighbors.png", "Same domain among the five nearest other intents",
                panels, list(splits), ("Original", "PCA 32"))


def main():
    args = options(__doc__, stage="diagnostics")
    root = args.work_dir / "outputs" / args.mode / "domain-diagnostics"
    raw = read_json(root / "runs.json", "14_domain_diagnostics.py")
    names = ["A", *args.cfg["splits"]["held_out"]]
    manifests = {name: prepared(args, name)[0] for name in names}
    summary = summarize(raw, args.cfg, manifests, minilm_rows(args))
    write_json(root / "summary.json", {
        "tfidf_distance": raw.get("tfidf_distance", "legacy"),
        **summary, "config": args.cfg, "keys": {s: m["key"] for s, m in manifests.items()},
        "embeddings": raw["embeddings"], "versions": raw["versions"],
    })
    note = "" if "tfidf_distance" in raw else "此表為舊版 TF-IDF 距離規則的歷史紀錄。\n\n"
    (root / "tables.md").write_text(note + tables(summary), encoding="utf-8")
    plots(root, summary["splits"])
    print(root)


if __name__ == "__main__":
    main()
