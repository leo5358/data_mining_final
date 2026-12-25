"""快取固定版本的 MiniLM 向量，評估 A 和 B1–B4 的未降維基準。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError

import sklearn
from _common import minilm_rows, options, prepared, write_json

from src.metrics import semantic_scores
from src.minilm import cached_embeddings, evaluation_sets


def main():
    args = options(__doc__, stage="baseline")
    cfg = args.cfg
    names = ["A", *cfg["splits"]["held_out"]]
    manifests = {name: prepared(args, name)[0] for name in names}
    rows = minilm_rows(args)
    row_index = {row.id: i for i, row in enumerate(rows)}
    subsets = {name: evaluation_sets(manifests[name], row_index, rows)[1] for name in names}

    config = cfg["minilm"]
    vectors, key, runtime = cached_embeddings(
        rows, cfg["dataset"]["revision"], config, args.embeddings / "minilm", args.data / "models/minilm"
    )
    report = {
        "revision": cfg["dataset"]["revision"],
        "embedding_key": key,
        "representation": "minilm",
        "minilm": config,
        "embedding_runtime": runtime,
        "sklearn": sklearn.__version__,
        "neighbors": cfg["neighbors"],
        "splits": {},
    }
    for name, evaluation in subsets.items():
        result = {"split_key": manifests[name]["key"]}
        for subset, (ids, indices, intents, domains) in evaluation.items():
            scores = semantic_scores(vectors[indices], ids, intents, domains, cfg["neighbors"])
            result[subset] = {"n": len(ids), "scores": scores}
            print(f"{name:2} {subset:9} n={len(ids):,}",
                  " ".join(f"{metric}={value:.4f}" for metric, value in scores.items()), flush=True)
        report["splits"][name] = result

    path = args.work_dir / "outputs" / args.mode / "minilm" / "original.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        write_json(pending, report)
        pending.replace(path)
    print(path)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, URLError, TimeoutError) as error:
        raise SystemExit(f"MiniLM 實驗失敗，{error}") from error
