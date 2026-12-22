"""對單一切分與種子比較原始向量和降維後的語意結構。"""

import numpy as np
import sklearn
from _common import input_vectors, options, prepared, write_json

from src.metrics import semantic_scores
from src.reducers import project, umap_metadata


def main():
    args = options(__doc__)
    meta, cache = prepared(args)
    extra = umap_metadata(args.seed) if args.method == "umap" else {}
    train, common, metadata = input_vectors(args, meta, cache)
    args.run.mkdir(parents=True, exist_ok=True)
    report = {
        "key": meta["key"],
        "representation": args.representation,
        **metadata,
        **extra,
        "revision": meta["revision"],
        "split": args.split,
        "method": args.method,
        "seed": args.seed,
        "n": common.shape[0],
        "sklearn": sklearn.__version__,
        "dimensions": args.cfg["dimensions"],
        "neighbors": args.cfg["neighbors"],
        "scores": {},
    }

    def evaluate(name, x):
        scores = semantic_scores(x, meta["common_ids"], meta["intents"], meta["domains"], report["neighbors"])
        report["scores"][name] = scores
        print(f"{name:>8}", " ".join(f"{k}={v:.4f}" for k, v in scores.items()), flush=True)

    path = args.run / "reduction.json"
    write_json(path, {**report, "status": "running"})
    try:
        evaluate("original", common)
        for d in report["dimensions"]:
            projected = project(train, common, args.method, d, args.seed)
            evaluate(str(d), projected)
            np.save(args.run / f"d{d}.npy", projected, allow_pickle=False)
    except Exception as error:
        write_json(path, {**report, "status": "failed", "error": str(error)})
        raise
    write_json(path, {**report, "status": "complete"})
    print(path)


if __name__ == "__main__":
    main()
