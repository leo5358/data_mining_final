"""彙整單一切分的全部 TF-IDF 種子，計算 d95 並繪製比較圖。"""

import json
import subprocess
import sys
from pathlib import Path

from _common import options, prepared, write_json
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.summary import METHODS, summarize


def collect(args):
    reports = {}
    for method in METHODS:
        for seed in args.cfg["seeds"]:
            label = f"{method}-{seed}"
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
                    "--seed",
                    str(seed),
                ]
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
        f"{dataset}   /   SETTING {report['split']}   /   TF-IDF",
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
    fig.text(
        0.06,
        0.77,
        f"{report['n']:,} test samples   ·   Seeds {', '.join(map(str, report['seeds']))}"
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
        for method, color, marker in [("svd", "#006f68", "o"), ("rp", "#b24924", "s")]:
            rows = report["methods"][method]["by_dimension"]
            values = [rows[str(d)][metric] for d in dims]
            ax.errorbar(
                dims,
                [v["mean"] for v in values],
                yerr=[v["sd"] for v in values] if len(report["seeds"]) > 1 else None,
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
        ncol=2,
    )
    note = "Error bars show ±1 sample SD. " if len(report["seeds"]) > 1 else ""
    if report["original"]["purity@15"] > 0:
        note += f"The left dashed line marks {report['threshold']:.0%} retention. "
    note += (
        f"The right dashed line marks the original NMI of {report['original']['domain_nmi']:.3f}."
    )
    fig.text(0.06, 0.043, note, color="#415b6a", fontsize=10)
    fig.savefig(path)


def main():
    args = options(__doc__, stage="summary")
    manifest, _ = prepared(args)
    try:
        report = summarize(collect(args), manifest, args.cfg)
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"未產生彙整，{error}") from error
    write_json(args.output / "summary.json", report)
    plot_summary(report, args.output / "retention.png", args.demo)
    print(
        f"{args.mode} / {args.split} | n={report['n']} | 原始 P@15={report['original']['purity@15']:.2%}"
    )
    print("    d    SVD retention    RP retention    SVD NMI    RP NMI")
    for d in sorted(report["dimensions"]):
        svd, rp = (report["methods"][method]["by_dimension"][str(d)] for method in ("svd", "rp"))
        ratios = [
            f"{row['retention']['mean']:.2%}" if row["retention"] else "N/A" for row in (svd, rp)
        ]
        print(
            f"{d:5} {ratios[0]:>16} {ratios[1]:>15}"
            f" {svd['domain_nmi']['mean']:10.4f} {rp['domain_nmi']['mean']:9.4f}"
        )
    for method, result in report["methods"].items():
        label = {"undefined": "原始純度為零，無法計算", "not_reached": "受測範圍內未達標"}
        print(f"{method}: d95 = {label.get(result['status'], result['d95'])}")
    print(args.output / "summary.json")
    print(args.output / "retention.png")


if __name__ == "__main__":
    main()
