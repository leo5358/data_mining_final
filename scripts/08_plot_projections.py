"""畫出同一批 C 樣本在各方法的二維投影，分別標示領域與代表性意圖。"""

import numpy as np
from _common import load_projection, options, prepared, projection_settings
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.geometry import geometry_indices
from src.summary import METHODS, REPRESENTATIONS, method_seeds, run_label, validate_grid

DOMAIN_COLORS = (
    "#10746c", "#d0522b", "#584aa7", "#b28b00", "#477ac0",
    "#be548d", "#63a343", "#553226", "#76808a", "#36abc0",
)
INTENT_COLORS = ("#126fb0", "#d54827", "#16845b", "#823cb0")


def legend(fig, names, palette, y):
    handles = [
        Line2D([], [], marker="o", markersize=6, color=color, linestyle="", label=name)
        for name, color in zip(names, palette)
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y), ncol=min(5, len(names)),
               frameon=False, fontsize=9, handletextpad=0.25, columnspacing=1.4, labelcolor="#334e5e")


def plot(args, coords, domains, intents, path):
    # Use a fixed rule, independent of any separation observed in the plots.
    names = sorted(set(domains))
    focus = names[0]
    selected = sorted(set(intents[domains == focus]))[:4]
    all_domains = set(domains).union(*args.cfg["splits"]["held_out"].values())
    colors = dict(zip(sorted(all_domains), DOMAIN_COLORS))
    dataset = "Synthetic demo" if args.demo else "CLINC150"
    rep = REPRESENTATIONS[args.representation]
    fig = Figure(figsize=(13, 9), dpi=150, facecolor="#fafbf9")
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.105, top=0.785, hspace=0.48, wspace=0.08)
    fig.text(0.05, 0.941, f"{dataset}   /   {rep}   /   SETTING {args.split}   /   C SUBSET",
             fontsize=11, weight="bold", color="#19665e")
    fig.text(0.05, 0.879, "Two-dimensional projections of held-out sentences",
             fontsize=21, weight="bold", color="#142f40")
    seed = args.cfg["seeds"][0]
    fig.text(0.05, 0.838, f"{len(domains):,} sentences   ·   Same rows in every panel   ·   "
             f"Seed {seed} for randomized methods   ·   Independent scales by method",
             color="#415b6a", fontsize=11)

    axes = fig.subplots(2, len(coords), sharex="col", sharey="col")
    for (method, xy), (top, bottom) in zip(coords.items(), axes.T, strict=True):
        top.set_title(METHODS[method], fontsize=11, pad=9, weight="bold", color="#142f40")
        for ax in (top, bottom):
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        # Use a square frame without stretching or trimming any coordinates.
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        radius = np.ptp(xy, axis=0).max() * 0.56 or 1
        top.set_xlim(center[0] - radius, center[0] + radius)
        top.set_ylim(center[1] - radius, center[1] + radius)
        top.scatter(*xy.T, c=[colors[d] for d in domains], s=7, linewidths=0, alpha=0.68)
        bottom.scatter(*xy.T, color="#c4d0d6", s=6, linewidths=0, alpha=0.45)
        for intent, color in zip(selected, INTENT_COLORS):
            bottom.scatter(*xy[intents == intent].T, color=color, s=15, linewidths=0, alpha=0.85)

    legend(fig, names, [colors[name] for name in names], 0.462)
    legend(fig, selected, INTENT_COLORS, 0.064)
    fig.text(0.5, 0.022, f"Highlighted intents from {focus}   ·   Other sentences in gray",
             ha="center", color="#415b6a", fontsize=10)
    fig.savefig(path)


def main():
    args = options(__doc__, stage="projections")
    validate_grid(args.cfg)
    if 2 not in args.cfg["dimensions"]:
        raise ValueError("設定檔未包含 2 維投影。")
    meta, _ = prepared(args)
    plan = method_seeds(args.representation, args.cfg["seeds"][:1], args.include_umap)
    settings = projection_settings(args, meta, plan)
    indices = geometry_indices(meta)
    coords = {}
    for method, seeds in plan.items():
        label = run_label(method, seeds[0])
        hashes = settings["projection_sha256"][label]
        coords[method] = load_projection(args.output / label, settings["n"], 2, hashes)[indices]
    output = args.output / "with-umap" if args.include_umap else args.output
    output.mkdir(parents=True, exist_ok=True)
    path = output / "projections.png"
    plot(args, coords, np.asarray(meta["domains"])[indices], np.asarray(meta["intents"])[indices], path)
    print(path)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"未產生投影圖，{error}") from error
