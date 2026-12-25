"""在 Setting A 重跑降維，量測分群、精確檢索、儲存量與 k-NN 分類。"""

import os
import platform
from importlib.metadata import version

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for name in THREADS:
    os.environ[name] = "1"


def main():
    # Set thread limits before importing libraries that initialise BLAS.
    from _common import input_vectors, minilm_rows, options, prepared, write_json

    from src.distances import TFIDF_DISTANCE
    from src.downstream import aggregate, benchmark
    from src.minilm import evaluation_sets
    from src.reducers import UMAP_PARAMS, umap_metadata
    from src.summary import method_seeds, validate_grid

    args = options(__doc__, stage="benchmark")
    if args.split != "A":
        raise SystemExit("僅支援 Setting A，未見領域不做 Train → Test 分類。")
    cfg = args.cfg
    downstream = cfg["downstream"]
    validate_grid({**cfg, "dimensions": downstream["dimensions"]})
    dimensions = [d for d in downstream["dimensions"] if not args.demo or d in cfg["dimensions"]]
    if not dimensions or not set(dimensions).issubset(cfg["dimensions"]):
        raise ValueError("請檢查 downstream.dimensions 與主實驗維度。")
    meta, cache = prepared(args)
    rows = minilm_rows(args)
    train_indices, _ = evaluation_sets(meta, {r.id: i for i, r in enumerate(rows)}, rows)
    labels = [rows[i].intent for i in train_indices]
    train, common, metadata = input_vectors(args, meta, cache)
    plan = method_seeds(args.representation, cfg["seeds"], args.include_umap)
    if args.representation == "tfidf":
        metadata["tfidf_distance"] = TFIDF_DISTANCE
    directory = args.output
    if args.include_umap:
        directory /= "with-umap"
        metadata.update(umap_params=UMAP_PARAMS,
                        umap_runtime=umap_metadata(cfg["seeds"][0])["umap_runtime"])
    path = directory / "benchmark.json"
    report = {
        **metadata, "key": meta["key"], "revision": meta["revision"], "split": args.split,
        "representation": args.representation, "n": common.shape[0], "train_n": train.shape[0],
        "input_dim": common.shape[1], "dimensions": dimensions, "seeds": cfg["seeds"],
        "neighbors": cfg["neighbors"], "n_init": downstream["n_init"],
        "n_clusters": len(set(meta["intents"])), "warmups": 1, "repeats": 3,
        "threads": {name: os.environ[name] for name in THREADS},
        "platform": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "results": {}, "status": "running",
    }
    write_json(path, report)
    try:
        for method, seeds in {"original": [None], **plan}.items():
            for d in [None] if method == "original" else dimensions:
                key = method if d is None else f"{method}-{d}"
                runs = []
                report["results"][key] = {"runs": runs}
                for seed in seeds:
                    print(args.representation, key, seed, flush=True)
                    runs.append(benchmark(train, common, meta, labels, cfg, method, d, seed))
                    write_json(path, report)
                summary = aggregate(runs)
                report["results"][key]["summary"] = summary
                print(summary, flush=True)
    except Exception as error:
        write_json(path, {**report, "status": "failed", "error": str(error)})
        raise
    write_json(path, {**report, "status": "complete"})
    print(path)


if __name__ == "__main__":
    main()
