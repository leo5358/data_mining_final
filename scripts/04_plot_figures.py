"""比較同一次實驗的原始基準與各維度的語意結構，輸出無需圖形介面的 PNG。"""

from _common import completed, options
from matplotlib.figure import Figure

from src.summary import METHODS, REPRESENTATIONS


def main():
    args = options(__doc__)
    _, _, report = completed(args)
    scores = report["scores"]
    dims = sorted(report["dimensions"])
    dataset = "Synthetic demo" if args.demo else "CLINC150"
    representation = REPRESENTATIONS[args.representation]
    method = METHODS[args.method]
    if args.seed is not None:
        method += f"   /   seed {args.seed}"

    fig = Figure(figsize=(10, 4.8), dpi=144)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.2, top=0.68, wspace=0.25)
    fig.text(
        0.07,
        0.90,
        f"{dataset}  /  {args.split}    ·    Semantic structure",
        fontsize=17,
        weight="bold",
        color="#172f44",
    )
    fig.text(
        0.07,
        0.83,
        f"{representation}   /   {method}   /   {report['n']:,} test samples",
        color="#506274",
        fontsize=10,
    )

    purity = {f"purity@{k}": f"P@{k}" for k in report["neighbors"]}
    domains = {"domain_nmi": "NMI", "domain_ari": "ARI"}
    for ax, (title, fields) in zip(
        fig.subplots(1, 2),
        [
            ("Intent neighborhood purity", purity),
            ("Domain alignment", domains),
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe5eb", linewidth=0.8)
        for i, (key, label) in enumerate(fields.items()):
            color = ("#15687c", "#b84d2c", "#674995")[i % 3]
            ax.axhline(scores["original"][key], color=color, ls="--", lw=1.2, alpha=0.75)
            ax.plot(
                dims,
                [scores[str(d)][key] for d in dims],
                marker="o",
                lw=2.1,
                label=label,
                color=color,
                markersize=5,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, labels=dims)
        ax.set_xlabel("Dimensions", color="#506274")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#acb8c4")
        ax.tick_params(length=0, pad=6, labelsize=9, colors="#425667")
        ax.margins(y=0.17)
        ax.legend(frameon=False, ncol=len(fields), fontsize=9, loc="best")
    fig.text(
        0.07,
        0.035,
        f"Dashed lines show each metric on the original {representation} vectors.",
        fontsize=9,
        color="#506274",
    )
    path = args.run / "structure.png"
    fig.savefig(path)
    print(path)


if __name__ == "__main__":
    main()
