"""快取固定版本的 MiniLM 向量，評估 A 和 B1–B4 的未降維基準。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError

from _common import options, prepared, write_json
import sklearn

from src.data_loader import demo_samples, load_clinc
from src.metrics import semantic_scores
from src.minilm import cached_embeddings


def evaluation_sets(manifest, row_index, rows):
    test_ids = manifest["test_ids"]
    common_ids = manifest["common_ids"]
    test, common = set(test_ids), set(common_ids)
    if len(test) != len(test_ids) or len(common) != len(common_ids) or not common.issubset(test):
        raise ValueError(f"{manifest['split']} 的共同評估集與 Test ID 不一致。")

    def aligned(ids):
        indices = [row_index[sample_id] for sample_id in ids]
        intents = [rows[i].intent for i in indices]
        domains = [rows[i].domain for i in indices]
        return ids, indices, intents, domains

    try:
        full = aligned(test_ids)
        shared = aligned(common_ids)
    except KeyError as error:
        raise ValueError(f"{manifest['split']} 包含資料集沒有的樣本 ID {error}。") from error
    if shared[2] != manifest["intents"] or shared[3] != manifest["domains"]:
        raise ValueError(f"{manifest['split']} 的共同評估集標籤與資料集不一致。")
    return {"common": shared, "full_test": full}


def main():
    args = options(__doc__, stage="baseline")
    cfg = args.cfg
    names = ["A", *cfg["splits"]["held_out"]]
    manifests = {name: prepared(args, name)[0] for name in names}
    if args.demo:
        rows = demo_samples(cfg["splits"]["held_out"])
    else:
        rows = load_clinc(args.data / "clinc150", cfg["dataset"])
    row_index = {row.id: i for i, row in enumerate(rows)}
    subsets = {name: evaluation_sets(manifests[name], row_index, rows) for name in names}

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
