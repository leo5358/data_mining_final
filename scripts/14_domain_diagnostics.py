"""在 A、B1–B4 評估逐句分群、意圖中心分群及跨意圖的同領域近鄰。"""

import platform
from importlib.metadata import version

from _common import minilm_rows, options, prepared, write_json

from src.data_loader import split_samples
from src.distances import TFIDF_DISTANCE
from src.domain_diagnostics import DENSE, measure
from src.embeddings import prepare_tfidf
from src.minilm import cached_embeddings, evaluation_sets
from src.reducers import project
from src.summary import validate_grid


def run(args, report, path):
    cfg = args.cfg
    validate_grid(cfg)
    rows = minilm_rows(args)
    index = {row.id: i for i, row in enumerate(rows)}
    dense = {}
    for rep in DENSE:
        dense[rep], key, runtime = cached_embeddings(
            rows, cfg["dataset"]["revision"], cfg[rep], args.embeddings / rep, args.data / "models" / rep
        )
        report["embeddings"][rep] = {"key": key, "runtime": runtime}

    for name in ["A", *cfg["splits"]["held_out"]]:
        meta, _ = prepared(args, name)
        train, subsets = evaluation_sets(meta, index, rows)
        common = subsets["common"].indices
        # Sparse NPZ has no row IDs. Rebuild from the pinned text and check the complete manifest.
        train_rows, test_rows = split_samples(rows, name, cfg["splits"])
        _, tfidf, rebuilt = prepare_tfidf(train_rows, test_rows, cfg)
        if rebuilt["key"] != meta["key"]:
            raise ValueError(f"{name} 的 TF-IDF 索引或樣本順序不符。")
        matrices = {"tfidf": tfidf}
        for rep, vectors in dense.items():
            matrices[rep] = vectors[common]
            matrices[rep + "-pca32"] = project(vectors[train], matrices[rep], "pca", 32, None)

        results = {}
        report["splits"][name] = {"key": meta["key"], "n": len(common), "settings": results}
        for label, x in matrices.items():
            print(name, label, x.shape, flush=True)
            results[label] = measure(x, meta, cfg)
        write_json(path, report)


def main():
    args = options(__doc__, stage="diagnostics")
    path = args.work_dir / "outputs" / args.mode / "domain-diagnostics" / "runs.json"
    report = {
        "status": "running", "tfidf_distance": TFIDF_DISTANCE, "config": args.cfg, "platform": platform.platform(),
        "python": platform.python_version(), "cpu": platform.processor(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "embeddings": {}, "splits": {},
    }
    write_json(path, report)
    try:
        run(args, report, path)
    except (Exception, SystemExit) as error:
        write_json(path, {**report, "status": "failed", "error": str(error)})
        raise
    write_json(path, {**report, "status": "complete"})
    print(path)


if __name__ == "__main__":
    main()
