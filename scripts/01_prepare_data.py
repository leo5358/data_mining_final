"""準備原始資料、五組切分、TF-IDF、共同評估集及 C 子集。"""

from collections import defaultdict
from dataclasses import asdict
from urllib.error import URLError

from _common import options, write_json
from scipy.sparse import save_npz

from src.data_loader import demo_samples, load_clinc, split_samples
from src.embeddings import prepare_tfidf


def main():
    args = options(__doc__, stage="prepare")
    cfg = args.cfg
    splits = cfg["splits"]
    if args.demo:
        rows = demo_samples(splits["held_out"])
    else:
        rows = load_clinc(args.data / "clinc150", cfg["dataset"], download=args.download)

    groups = defaultdict(list)
    for row in rows:
        groups[row.text_key].append(row)
    duplicates = [[asdict(row) for row in group] for group in groups.values() if len(group) > 1]
    write_json(args.splits / "duplicates.json", duplicates)
    print(f"{args.mode} | {len(rows)} 筆，{len(duplicates)} 組重複文字")
    for name in ["A", *splits["held_out"]]:
        train, test = split_samples(rows, name, splits)
        train_x, common_x, manifest = prepare_tfidf(train, test, cfg)
        cache = args.embeddings / manifest["key"]
        cache.mkdir(parents=True, exist_ok=True)
        save_npz(cache / "train.npz", train_x)
        save_npz(cache / "common.npz", common_x)
        write_json(args.splits / f"{name}.json", {**manifest, "split": name, "splits": splits})
        print(
            f"{name:2} train={len(train)} test={len(test)} zero={len(manifest['zero_ids'])} "
            f"common={common_x.shape[0]} C={len(manifest['geometry_ids'])}"
        )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, URLError, TimeoutError) as error:
        raise SystemExit(f"資料準備失敗，{error}") from error
