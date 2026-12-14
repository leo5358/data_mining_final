"""在共同評估集上執行 KMeans，對照原始與投影後的分群品質。"""

import numpy as np
from _common import completed, options, write_json
from scipy.sparse import load_npz

from src.downstream import cluster_intents


def main():
    args = options(__doc__)
    meta, cache, report = completed(args)
    config = args.cfg["downstream"]
    scores = {}

    def evaluate(name, x):
        scores[name] = cluster_intents(x, meta["intents"], args.seed, config["n_init"])
        print(f"{name:>8}", scores[name])

    evaluate("original", load_npz(cache / "common.npz"))
    for d in config["dimensions"]:
        if d in report["dimensions"]:
            evaluate(str(d), np.load(args.run / f"d{d}.npy", allow_pickle=False))
    path = args.run / "downstream.json"
    write_json(
        path,
        {
            "key": meta["key"],
            "split": args.split,
            "method": args.method,
            "seed": args.seed,
            "n_init": config["n_init"],
            "scores": scores,
        },
    )
    print(path)


if __name__ == "__main__":
    main()
