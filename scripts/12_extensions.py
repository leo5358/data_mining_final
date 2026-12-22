"""評估 MiniLM 的重建式 AE、768 維 BGE 與 PCA 白化對照。"""

import platform
from importlib.metadata import version

from _common import minilm_rows, options, prepared, write_json

from src.extensions import evaluate_split
from src.minilm import cached_embeddings, evaluation_sets
from src.summary import THRESHOLD, validate_grid


def main():
    args = options(__doc__, stage="extensions")
    cfg = args.cfg
    validate_grid(cfg)
    if 15 not in cfg["neighbors"]:
        raise ValueError("d95 需要 P@15。")
    rep = args.representation
    rows = minilm_rows(args)
    index = {r.id: i for i, r in enumerate(rows)}
    splits = ["A", *cfg["splits"]["held_out"]]
    manifests = {name: prepared(args, name)[0] for name in splits}
    subsets = {name: evaluation_sets(meta, index, rows) for name, meta in manifests.items()}
    vectors, key, runtime = cached_embeddings(
        rows, cfg["dataset"]["revision"], cfg[rep], args.embeddings / rep, args.data / "models" / rep
    )
    report = {
        "status": "running", "representation": rep, "embedding_key": key, "embedding_runtime": runtime,
        "platform": platform.platform(), "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "threshold": THRESHOLD, "config": cfg, "splits": {},
    }
    output = args.work_dir / "outputs" / args.mode / "extensions" / f"{rep}.json"
    write_json(output, report)
    try:
        for name, (train, subsets_for_split) in subsets.items():
            report["splits"][name] = evaluate_split(
                vectors[train], vectors[subsets_for_split["common"].indices],
                [rows[i] for i in train], manifests[name], cfg, rep,
            )
            write_json(output, report)
    except Exception as error:
        write_json(output, {**report, "status": "failed", "error": str(error)})
        raise
    write_json(output, {**report, "status": "complete"})
    print(output)


if __name__ == "__main__":
    main()
