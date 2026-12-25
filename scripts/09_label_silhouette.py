"""在整份共同評估集，以真實意圖及領域為標籤比較各方法的 Silhouette。"""

from _common import (
    input_vectors,
    measure_method,
    options,
    prepared,
    projection_settings,
    write_json,
)

from src.metrics import label_silhouettes
from src.summary import method_seeds, validate_grid


def main():
    args = options(__doc__, stage="silhouette")
    validate_grid(args.cfg)
    meta, cache = prepared(args)
    _, common, metadata = input_vectors(args, meta, cache, include_train=False)
    plan = method_seeds(args.representation, args.cfg["seeds"], args.include_umap)
    settings = projection_settings(args, meta, plan, metadata)

    def evaluate(x):
        return label_silhouettes(x, meta["intents"], meta["domains"])

    settings.update(original=evaluate(common), tfidf=meta["tfidf"], seeds=args.cfg["seeds"])
    print(args.split, "original", settings["original"], flush=True)
    methods = {
        method: measure_method(args.output, settings, method, seeds, evaluate)
        for method, seeds in plan.items()
    }
    output = args.output / "with-umap" if args.include_umap else args.output
    path = output / "label_silhouette.json"
    write_json(path, {**settings, "methods": methods})
    print(path)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"未產生 Silhouette 彙整，{error}") from error
