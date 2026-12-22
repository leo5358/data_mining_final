"""在固定 C 子集比較原始與已投影座標，彙整單一方法的所有種子。"""

import numpy as np
from _common import input_vectors, options, prepared, read_json, write_json

from src.geometry import Geometry, geometry_indices
from src.reducers import UMAP_PARAMS
from src.summary import describe, method_seeds, run_label, run_settings, validate_grid, validate_run


def main():
    args = options(__doc__, stage="geometry")
    validate_grid(args.cfg)
    meta, cache = prepared(args)
    _, common, metadata = input_vectors(args, meta, cache, include_train=False)
    expected = {**run_settings(meta, args.cfg, args.representation), **metadata}
    seeds = method_seeds(args.representation, args.cfg["seeds"], include_umap=True)[args.method]
    runs = {}
    for seed in seeds:
        label = run_label(args.method, seed)
        path = args.output / label
        run = read_json(path / "reduction.json", "02_run_reduction.py")
        expected.update(validate_run(run, expected, args.method, seed))
        runs[label] = path

    if args.method == "umap":
        expected["umap_params"] = UMAP_PARAMS
    indices = geometry_indices(meta)
    geometry = Geometry(
        common[indices], np.asarray(meta["intents"])[indices], np.asarray(meta["domains"])[indices]
    )
    print("original", geometry.original, flush=True)
    scores = {}
    by_dimension = {}
    for d in expected["dimensions"]:
        rows = {}
        for label, path in runs.items():
            file = path / f"d{d}.npy"
            if not file.is_file():
                raise SystemExit(f"找不到 {file}，請重新執行 02_run_reduction.py。")
            x = np.load(file, allow_pickle=False)
            if x.shape != (expected["n"], d) or not np.isfinite(x).all():
                raise SystemExit(f"{file} 的投影維度異常或含有非有限值。")
            rows[label] = geometry.evaluate(x[indices])
        scores[str(d)] = rows
        by_dimension[str(d)] = {}
        for name in geometry.original:
            values = [row[name] for row in rows.values()]
            by_dimension[str(d)][name] = describe(values) if None not in values else None
        print(d, by_dimension[str(d)], flush=True)

    output = args.output / "geometry" / f"{args.method}.json"
    write_json(output, {
        **expected,
        "method": args.method,
        "seeds": seeds,
        "geometry_n": len(indices),
        "k": geometry.k,
        "original": geometry.original,
        "scores": scores,
        "by_dimension": by_dimension,
    })
    print(output)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"未產生幾何彙整，{error}") from error
