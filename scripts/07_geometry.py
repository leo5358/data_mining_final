"""從各次投影擷取固定 C 子集，計算單一方法或跨領域的幾何保真度。"""

import numpy as np
from _common import (
    input_vectors,
    measure_method,
    options,
    prepared,
    projection_settings,
    write_json,
)
from matplotlib.figure import Figure

from src.geometry import Geometry, geometry_indices
from src.summary import (
    METHODS,
    REPRESENTATIONS,
    method_seeds,
    run_label,
    summarize_held_out_geometry,
    validate_grid,
)


def measure_split(args, split, plan):
    meta, cache = prepared(args, split)
    _, common, metadata = input_vectors(args, meta, cache, include_train=False)
    settings = projection_settings(args, meta, plan, metadata)
    indices = geometry_indices(meta)
    geometry = Geometry(
        common[indices], np.asarray(meta["intents"])[indices], np.asarray(meta["domains"])[indices]
    )
    settings.update(geometry_n=len(indices), k=geometry.k, original=geometry.original, tfidf=meta["tfidf"])
    print(split, "original", geometry.original, flush=True)
    directory = args.output.parent / split
    methods = {}
    for method, seeds in plan.items():
        result = measure_method(directory, settings, method, seeds, lambda x: geometry.evaluate(x[indices]))
        methods[method] = result
        # Keep the single-method files independent of optional comparisons.
        fields = {key: value for key, value in settings.items()
                  if method == "umap" or not key.startswith("umap_")}
        fields["projection_sha256"] = {
            run_label(method, s): settings["projection_sha256"][run_label(method, s)] for s in seeds
        }
        output = directory / "geometry" / f"{method}.json"
        write_json(output, {**fields, "method": method, **result})
        print(output)
    return {**settings, "seeds": args.cfg["seeds"], "methods": methods}


def plot_geometry(report, path, demo):
    dims = sorted(report["dimensions"])
    means = report["equal_weight_mean"]
    fig = Figure(figsize=(12, 8), dpi=160, facecolor="#fafbf9")
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.17, top=0.79, hspace=0.48, wspace=0.23)
    dataset = "Synthetic demo" if demo else "CLINC150"
    name = REPRESENTATIONS[report["representation"]]
    fig.text(0.07, 0.93, f"{dataset}   /   {name}   /   SETTING C", weight="bold",
             fontsize=11, color="#19665e")
    fig.text(0.07, 0.865, "Geometry in held-out domains", weight="bold", fontsize=23,
             color="#142f40")
    k = report["k"]
    panels = {
        "trustworthiness": f"Trustworthiness at {k}",
        "continuity": f"Continuity at {k}",
        "spearman": "Pairwise distances · Spearman ρ",
        "distance_ratio": "Mean distance ratio · across / within domains",
    }
    axes = fig.subplots(2, 2, sharex=True)
    for ax, (metric, title) in zip(axes.flat, panels.items(), strict=True):
        ax.set_title(title, loc="left", pad=9, weight="bold", fontsize=11, color="#142f40")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, labels=dims)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#415b6a")
        ax.grid(axis="y", color="#e4e9e7")
        ax.set_axisbelow(True)
        for method, rows in means["by_method"].items():
            color, marker = {"rp": ("#b24924", "s"), "umap": ("#5442a4", "^")}.get(
                method, ("#006f68", "o")
            )
            ax.plot(dims, [rows[str(d)][metric] for d in dims], marker=marker, color=color,
                    lw=2, markersize=5, label=METHODS[method])
        if metric == "distance_ratio" and means["original"][metric] is not None:
            ax.axhline(means["original"][metric], color="#516575", ls="--", lw=1.2,
                       label="Original ratio")
        if metric in ("trustworthiness", "continuity"):
            ax.set_ylim(top=1.02)
    for ax in axes[-1]:
        ax.set_xlabel("Dimensions", color="#415b6a", labelpad=6)
    fig.legend(*axes[1, 1].get_legend_handles_labels(), loc="lower left", frameon=False,
               bbox_to_anchor=(0.058, 0.057), ncol=4)
    fig.text(0.07, 0.033, "Means weight each held-out split equally. The ratio uses different "
             "intents for within-domain pairs.", color="#415b6a", fontsize=10)
    fig.savefig(path)


def main():
    args = options(__doc__, stage="geometry")
    validate_grid(args.cfg)
    seeds = args.cfg["seeds"]
    if not args.cross_domain:
        plan = method_seeds(args.representation, seeds, include_umap=True)
        measure_split(args, args.split, {args.method: plan[args.method]})
        return

    held_out = args.cfg["splits"]["held_out"]
    plan = method_seeds(args.representation, seeds, args.include_umap)
    splits = {split: measure_split(args, split, plan) for split in held_out}
    report = summarize_held_out_geometry(splits, held_out)
    output = args.output.parent / "cross-domain"
    if args.include_umap:
        output = output / "with-umap"
    write_json(output / "geometry.json", report)
    plot_geometry(report, output / "geometry.png", args.demo)
    print(output / "geometry.json")
    print(output / "geometry.png")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"未產生幾何彙整，{error}") from error
