"""彙整降維實驗，計算各切分的 d95 並比較留出領域。"""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from _common import options, prepared, write_json
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.summary import (
    METHODS,
    REPRESENTATIONS,
    method_seeds,
    run_label,
    summarize,
    summarize_held_out,
)


def collect(args):
    reports = {}
    for method, seeds in method_seeds(args.representation, args.cfg["seeds"], args.include_umap).items():
        for seed in seeds:
            label = run_label(method, seed)
            path = args.output / label / "reduction.json"
            if not path.exists() and args.run_missing:
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("02_run_reduction.py")),
                    "--config",
                    str(args.config),
                    "--work-dir",
                    str(args.work_dir),
                    "--split",
                    args.split,
                    "--method",
                    method,
                    "--representation",
                    args.representation,
                ]
                if seed is not None:
                    command.extend(["--seed", str(seed)])
                if args.demo:
                    command.append("--demo")
                subprocess.run(command, check=True)
            if path.is_file():
                try:
                    reports[label] = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path} 無法解析，請重跑該次實驗。") from error
    return reports


def plot_summary(report, path, demo):
    dims = sorted(report["dimensions"])
    dataset = "Synthetic demo" if demo else "CLINC150"
    fig = Figure(figsize=(12, 6.75), dpi=160, facecolor="#fafbf9")
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.22, top=0.68, wspace=0.24)
    fig.text(
        0.06,
        0.91,
        f"{dataset}   /   SETTING {report['split']}   /   {REPRESENTATIONS[report['representation']]}",
        weight="bold",
        fontsize=11,
        color="#19665e",
    )
    fig.text(
        0.06,
        0.83,
        "Intent retention and domain alignment",
        fontsize=23,
        weight="bold",
        color="#142f40",
    )
    seed_label = "PCA once, random seeds" if "pca" in report["methods"] else "Seeds"
    fig.text(
        0.06,
        0.77,
        f"{report['n']:,} test samples   ·   {seed_label} {', '.join(map(str, report['seeds']))}"
        f"   ·   Original P@15 = {report['original']['purity@15']:.2%}",
        color="#415b6a",
        fontsize=11,
    )

    left, right = fig.subplots(1, 2)
    for ax, metric, heading in [
        (left, "retention", "P@15 relative to original"),
        (right, "domain_nmi", "Intent centroids vs. true domains (NMI)"),
    ]:
        ax.set_title(heading, loc="left", pad=14, weight="bold", fontsize=12, color="#142f40")
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, labels=dims)
        ax.set_xlabel("Dimensions", color="#415b6a", labelpad=8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10, colors="#415b6a")
        ax.grid(axis="y", color="#e4e9e7")
        ax.set_axisbelow(True)
        if ax is left and report["original"]["purity@15"] == 0:
            ax.text(0.5, 0.5, "Undefined (original P@15 = 0)", ha="center", transform=ax.transAxes)
            continue
        ref = report["threshold"] if ax is left else report["original"][metric]
        styles = {"rp": ("#b24924", "s"), "umap": ("#5442a4", "^")}
        for method in report["methods"]:
            color, marker = styles.get(method, ("#006f68", "o"))
            rows = report["methods"][method]["by_dimension"]
            values = [rows[str(d)][metric] for d in dims]
            ax.errorbar(
                dims,
                [v["mean"] for v in values],
                yerr=[v["sd"] for v in values] if values[0]["sd"] is not None else None,
                label=METHODS[method],
                marker=marker,
                color=color,
                markersize=6,
                lw=2.2,
                elinewidth=1.2,
                capsize=3,
            )
        ax.axhline(ref, ls="--", color="#516575", lw=1.3)
        ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], ref * 1.14))
        if ax is left:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(
        *right.get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.055, 0.067),
        frameon=False,
        ncol=len(report["methods"]),
    )
    note = "Error bars show ±1 sample SD. " if len(report["seeds"]) > 1 else ""
    if report["original"]["purity@15"] > 0:
        note += f"The left dashed line marks {report['threshold']:.0%} retention. "
    note += (
        f"The right dashed line marks the original NMI of {report['original']['domain_nmi']:.3f}."
    )
    fig.text(0.06, 0.043, note, color="#415b6a", fontsize=10)
    fig.savefig(path)


def plot_held_out(report, path, demo):
    dims = sorted(report["dimensions"])
    dataset = "Synthetic demo" if demo else "CLINC150"
    methods = report["equal_weight_mean"]["by_method"]
    fig = Figure(figsize=(12, 2 + 3 * len(methods)), dpi=160, facecolor="#fafbf9")
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.16, top=0.81, hspace=0.44, wspace=0.28)
    fig.text(0.07, 0.93, f"{dataset}   /   {REPRESENTATIONS[report['representation']]}", weight="bold", fontsize=11, color="#19665e")
    fig.text(0.07, 0.87, "Generalization to held-out domains", weight="bold", fontsize=24, color="#142f40")
    axes = fig.subplots(len(methods), 2, sharex=True, sharey="col")
    colors = ("#00796d", "#bb562a", "#4a6bb5", "#9a4a78")
    for method, (left, right) in zip(methods, axes, strict=True):
        name = METHODS[method]
        for ax, heading, key, reference in [
            (left, "P@15 relative to original", "retention", report["threshold"]),
            (right, "Change in domain NMI", "domain_nmi_delta", 0),
        ]:
            ax.set_title(f"{name} · {heading}", loc="left", fontsize=11, color="#142f40")
            ax.set_xscale("log", base=2)
            ax.set_xticks(dims, labels=dims)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, colors="#415b6a")
            ax.grid(axis="y", color="#e4e9e7")
            ax.axhline(reference, color="#687c87", lw=1, ls="--")

            for index, (split, summary) in enumerate(report["splits"].items()):
                rows = summary["methods"][method]["by_dimension"]
                if ax is left:
                    values = [rows[str(d)]["retention"] for d in dims]
                    values = [v["mean"] if v is not None else None for v in values]
                else:
                    values = [rows[str(d)]["domain_nmi"]["delta"] for d in dims]
                ax.plot(dims, values, color=colors[index % len(colors)], lw=1.4, label=split)

            rows = report["equal_weight_mean"]["by_method"][method]
            ax.plot(dims, [rows[str(d)][key] for d in dims], color="#142f40", marker="o",
                    lw=2.3, markersize=4, label="Equal-weight mean")
            if ax is left:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes[-1]:
        ax.set_xlabel("Dimensions", color="#415b6a")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="lower left",
               bbox_to_anchor=(0.065, 0.062), frameon=False, ncol=min(5, len(report["splits"]) + 1))
    fig.text(
        0.07, 0.04,
        f"Dashed lines mark {report['threshold']:.0%} retention and zero change from the original NMI.",
        color="#415b6a", fontsize=10,
    )
    fig.savefig(path)


def summary_dir(args):
    return args.output / "with-umap" if args.include_umap else args.output


def summarize_split(args):
    manifest, _ = prepared(args)
    try:
        report = summarize(
            collect(args), manifest, args.cfg, args.representation, include_umap=args.include_umap
        )
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"{args.split} 未產生彙整，{error}") from error
    write_json(summary_dir(args) / "summary.json", report)
    plot_summary(report, summary_dir(args) / "retention.png", args.demo)
    return report


def print_summary(report, args):
    print(
        f"{args.mode} / {args.representation} / {args.split} | n={report['n']} | 原始 P@15={report['original']['purity@15']:.2%}"
    )
    print("    d", *(f"{method.upper():>8} retention     NMI" for method in report["methods"]))
    for d in sorted(report["dimensions"]):
        cells = []
        for result in report["methods"].values():
            row = result["by_dimension"][str(d)]
            ratio = f"{row['retention']['mean']:.2%}" if row["retention"] else "N/A"
            cells.append(f"{ratio:>18} {row['domain_nmi']['mean']:7.4f}")
        print(f"{d:5}", *cells)
    for method, result in report["methods"].items():
        label = {"undefined": "原始純度為零，無法計算", "not_reached": "受測範圍內未達標"}
        print(f"{method}: d95 = {label.get(result['status'], result['d95'])}")
    print(summary_dir(args) / "summary.json")
    print(summary_dir(args) / "retention.png")


def main():
    args = options(__doc__, stage="summary")
    if not args.cross_domain:
        print_summary(summarize_split(args), args)
        return

    held_out = args.cfg["splits"]["held_out"]
    root = args.output.parent
    splits = {}
    for split in held_out:
        split_args = Namespace(**{**vars(args), "split": split, "output": root / split})
        splits[split] = summarize_split(split_args)
        print_summary(splits[split], split_args)
    try:
        report = summarize_held_out(splits, held_out)
    except ValueError as error:
        raise SystemExit(f"未產生跨領域彙整，{error}") from error
    output = root / "cross-domain"
    if args.include_umap:
        output = output / "with-umap"
    write_json(output / "summary.json", report)
    plot_held_out(report, output / "retention.png", args.demo)
    print(output / "summary.json")
    print(output / "retention.png")


if __name__ == "__main__":
    main()
