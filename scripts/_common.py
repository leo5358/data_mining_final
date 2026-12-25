"""Shared arguments and local artifact paths for the numbered commands."""

import argparse
import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Allow "python scripts/01_prepare_data.py" from any directory.

from src.summary import (
    COMPARISONS,
    METHODS,
    REPRESENTATIONS,
    describe,
    run_label,
    run_settings,
    validate_run,
)


def options(description: str, *, stage: str = "run"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--demo", action="store_true", help="使用合成資料（MiniLM 和 BGE 首次仍需取得模型）")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--work-dir", type=Path, default=ROOT, help="data/ 與 outputs/ 的父目錄")
    if stage == "live":
        parser.add_argument("--sample-id", help="要展示的 B1 樣本 ID，預設選第一筆")
    if stage == "extensions":
        parser.add_argument("--representation", choices=("minilm", "bge"), required=True)
    elif stage == "prepare":
        parser.add_argument("--download", action="store_true", help="下載缺少的 CLINC150 檔案")
    elif stage in ("run", "summary", "geometry", "projections", "silhouette", "benchmark"):
        parser.add_argument("--representation", choices=REPRESENTATIONS, default="tfidf")
        split_options = parser.add_mutually_exclusive_group()
        split_options.add_argument("--split", default="A", help="A 或設定檔中的 B1–B4")
    if stage in ("summary", "geometry"):
        split_options.add_argument("--cross-domain", action="store_true", help="彙整各留出領域組及其等權平均")
    if stage in ("summary", "geometry", "projections", "silhouette", "benchmark"):
        parser.add_argument("--include-umap", action="store_true", help="在兩種基準方法之外加入 UMAP")
    if stage == "summary":
        parser.add_argument("--run-missing", action="store_true", help="先執行缺少的降維實驗")
    elif stage in ("run", "geometry"):
        parser.add_argument("--method", choices=METHODS)
    if stage == "run":
        parser.add_argument("--seed", type=int, help="預設使用設定檔中的第一個種子")

    args = parser.parse_args()
    if stage == "live" and args.demo:
        parser.error("正式展示只用 CLINC150，合成資料請執行 make demo。")
    if stage == "geometry":
        if args.cross_domain and args.method:
            parser.error("--cross-domain 會比較多個方法，請省略 --method。")
        if args.include_umap and not args.cross_domain:
            parser.error("單組 UMAP 幾何評估請使用 --method umap。")
    args.cfg = cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.mode = "demo" if args.demo else "clinc150"
    if args.demo:
        if stage == "prepare" and args.download:
            parser.error("--demo 和 --download 不能同時使用。")
        cfg["dataset"]["revision"] = "synthetic-v1"
        cfg["dimensions"] = cfg["demo"]["dimensions"]
        for key in ("test_per_intent", "geometry_per_intent"):
            cfg["splits"][key] = cfg["demo"][key]

    args.data = args.work_dir / "data"
    args.splits = args.data / "splits" / args.mode
    args.embeddings = args.data / "embeddings" / args.mode
    if stage in ("run", "summary", "geometry", "projections", "silhouette", "benchmark"):
        if args.split not in ["A", *cfg["splits"]["held_out"]]:
            parser.error(f"未知的切分 {args.split}")
        root = args.work_dir / "outputs" / args.mode
        if args.representation == "minilm":
            root = root / "minilm"
        args.output = root / args.split
    if stage == "run" or (stage == "geometry" and not args.cross_domain):
        methods = (*COMPARISONS[args.representation], "umap")
        args.method = args.method or methods[0]
        if args.method not in methods:
            parser.error(f"{args.representation} 只支援 {'、'.join(methods)}。")
    if stage == "run":
        if args.method == "pca":
            if args.seed is not None:
                parser.error("PCA 使用完整 SVD，不需指定 --seed。")
        elif args.seed is None:
            args.seed = cfg["seeds"][0]
        args.run = args.output / run_label(args.method, args.seed)
    return args


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path, step):
    if not path.is_file():
        raise SystemExit(f"找不到 {path}，請先用相同設定執行 {step}。")
    return json.loads(path.read_text(encoding="utf-8"))


def projection_settings(args, manifest, plan, metadata=None):
    """Validate every contributing run against the same split and representation."""
    from src.reducers import UMAP_PARAMS

    expected = {**run_settings(manifest, args.cfg, args.representation), **(metadata or {})}
    directory = args.output.parent / manifest["split"]
    hashes = {}
    for method, seeds in plan.items():
        for seed in seeds:
            label = run_label(method, seed)
            run = read_json(directory / label / "reduction.json", "02_run_reduction.py")
            expected.update(validate_run(run, expected, method, seed))
            hashes[label] = run.get("projection_sha256")
    if "umap" in plan:
        expected["umap_params"] = UMAP_PARAMS
    return {**expected, "projection_sha256": hashes}


def load_projection(directory, n, dimension, hashes):
    import numpy as np

    path = directory / f"d{dimension}.npy"
    if not path.is_file():
        raise SystemExit(f"找不到 {path}，請重新執行 02_run_reduction.py。")
    expected = hashes.get(str(dimension)) if isinstance(hashes, dict) else None
    if not expected:
        raise ValueError(f"{path} 缺少 SHA-256，請重新執行 02_run_reduction.py。")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"{path} 的 SHA-256 不符，請重新執行 02_run_reduction.py。")
    x = np.load(BytesIO(payload), allow_pickle=False)
    if x.shape != (n, dimension) or not np.isfinite(x).all():
        raise ValueError(f"{path} 的投影維度異常或含有非有限值。")
    return x


def measure_method(directory, settings, method, seeds, evaluate):
    scores = {}
    by_dimension = {}
    for d in settings["dimensions"]:
        rows = {}
        for seed in seeds:
            label = run_label(method, seed)
            x = load_projection(directory / label, settings["n"], d, settings["projection_sha256"][label])
            rows[label] = evaluate(x)
        scores[str(d)] = rows
        by_dimension[str(d)] = {}
        for name in settings["original"]:
            values = [row[name] for row in rows.values()]
            by_dimension[str(d)][name] = describe(values) if None not in values else None
        print(settings["split"], method, d, by_dimension[str(d)], flush=True)
    return {"seeds": seeds, "scores": scores, "by_dimension": by_dimension}


def prepared(args, split=None):
    from src.embeddings import manifest_key

    split = args.split if split is None else split
    manifest = read_json(args.splits / f"{split}.json", "01_prepare_data.py")
    if (
        manifest["split"] != split
        or manifest["revision"] != args.cfg["dataset"]["revision"]
        or manifest["tfidf"] != args.cfg["tfidf"]
        or manifest["splits"] != args.cfg["splits"]
    ):
        raise SystemExit("切分或 TF-IDF 設定已更改，請重新執行 01_prepare_data.py。")
    if manifest.get("key") != manifest_key(manifest):
        raise SystemExit(f"{split} 的樣本索引雜湊不符，請重新執行 01_prepare_data.py。")
    return manifest, args.embeddings / manifest["key"]


def minilm_rows(args):
    from src.data_loader import demo_samples, load_clinc

    if args.demo:
        return demo_samples(args.cfg["splits"]["held_out"])
    return load_clinc(args.data / "clinc150", args.cfg["dataset"])


def input_vectors(args, manifest, cache, *, include_train=True):
    from scipy.sparse import load_npz

    if args.representation == "tfidf":
        train = load_npz(cache / "train.npz") if include_train else None
        return train, load_npz(cache / "common.npz"), {}

    from src.minilm import cached_embeddings, evaluation_sets

    rows = minilm_rows(args)
    train, subsets = evaluation_sets(manifest, {r.id: i for i, r in enumerate(rows)}, rows)
    config = args.cfg["minilm"]
    vectors, key, runtime = cached_embeddings(
        rows, manifest["revision"], config, args.embeddings / "minilm", args.data / "models/minilm"
    )
    metadata = {"minilm": config, "embedding_key": key, "embedding_runtime": runtime}
    train_vectors = vectors[train] if include_train else None
    return train_vectors, vectors[subsets["common"].indices], metadata


def completed(args):
    manifest, cache = prepared(args)
    report = read_json(args.run / "reduction.json", "02_run_reduction.py")
    try:
        expected = run_settings(manifest, args.cfg, args.representation)
        validate_run(report, expected, args.method, args.seed)
    except ValueError as error:
        raise SystemExit(f"{error} 請重新執行 02_run_reduction.py。") from error
    return manifest, cache, report
