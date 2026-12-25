"""在共同評估集上執行 KMeans，對照原始與投影後的分群品質。"""

from _common import completed, input_vectors, load_projection, options, write_json

from src.downstream import cluster_intents


def main():
    args = options(__doc__)
    meta, cache, report = completed(args)
    config = args.cfg["downstream"]
    scores = {}
    seed = args.seed if args.seed is not None else args.cfg["seeds"][0]
    _, common, metadata = input_vectors(args, meta, cache, include_train=False)
    if any(report[field] != value for field, value in metadata.items()):
        raise SystemExit("MiniLM 快取與降維結果不符，請重新執行 02_run_reduction.py。")

    def evaluate(name, x):
        scores[name] = cluster_intents(x, meta["intents"], seed, config["n_init"])
        print(f"{name:>8}", scores[name])

    evaluate("original", common)
    for d in config["dimensions"]:
        if d in report["dimensions"]:
            x = load_projection(args.run, report["n"], d, report.get("projection_sha256"))
            evaluate(str(d), x)
    path = args.run / "downstream.json"
    write_json(
        path,
        {
            "key": meta["key"],
            "split": args.split,
            "method": args.method,
            "seed": seed,
            "representation": args.representation,
            **metadata,
            "n_init": config["n_init"],
            "scores": scores,
        },
    )
    print(path)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from error
