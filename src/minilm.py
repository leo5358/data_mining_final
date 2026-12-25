"""Encode and cache the pinned ONNX sentence vectors across dataset splits."""

import json
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import NamedTuple
from urllib.request import urlopen
from zipfile import BadZipFile

import numpy as np


def model_file(directory, config, name):
    path = directory / config["revision"] / Path(name).name
    expected = config["sha256"][name]

    def verify(candidate):
        with candidate.open("rb") as result:
            if file_digest(result, "sha256").hexdigest() != expected:
                raise ValueError(f"{candidate} 的 SHA-256 與模型設定不符。")

    if path.is_file():
        verify(path)
        return path

    url = f"https://huggingface.co/{config['model']}/resolve/{config['revision']}/{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        with urlopen(url, timeout=60) as response, pending.open("wb") as result:
            copyfileobj(response, result)
        verify(pending)
        pending.replace(path)
    return path


def pool_tokens(hidden, attention_mask, pooling):
    if pooling == "cls":
        return hidden[:, 0, :]
    if pooling == "mean":
        mask = attention_mask.astype(np.float32)[..., None]
        return (hidden * mask).sum(axis=1) / mask.sum(axis=1)
    raise ValueError(f"未知的 pooling 設定 {pooling}")


def encode(texts, config, model_directory):
    try:
        import onnxruntime as ort
        import tokenizers
    except ImportError as error:
        raise ValueError("請先以 python -m pip install -r requirements-minilm.txt 安裝 ONNX 相依套件。") from error

    tokenizer = tokenizers.Tokenizer.from_file(str(model_file(model_directory, config, "tokenizer.json")))
    tokenizer.enable_truncation(max_length=config["max_length"])
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(model_file(model_directory, config, "onnx/model.onnx")),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    vectors = np.empty((len(texts), config["dimensions"]), dtype=np.float32)
    size = config["batch_size"]
    for start in range(0, len(texts), size):
        batch = tokenizer.encode_batch([config.get("prefix", "") + text
                                        for text in texts[start : start + size]])
        inputs = {
            "input_ids": np.asarray([row.ids for row in batch], dtype=np.int64),
            "attention_mask": np.asarray([row.attention_mask for row in batch], dtype=np.int64),
            "token_type_ids": np.asarray([row.type_ids for row in batch], dtype=np.int64),
        }
        hidden, = session.run(["last_hidden_state"], inputs)
        pooled = pool_tokens(hidden, inputs["attention_mask"], config.get("pooling", "mean"))
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("模型產生零向量或非有限值。")
        vectors[start : start + len(batch)] = pooled / norms

    return vectors, {"onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__}


def embedding_key(rows, dataset_revision, config):
    ids = [row.id for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("向量快取需要非空且 ID 不重複的資料。")
    texts = [row.text for row in rows]
    # Include text and order so changing an utterance cannot reuse the old vector.
    schema = "minilm-onnx-v1" if "pooling" not in config else "sentence-onnx-v1"
    identity = [schema, dataset_revision, config, list(zip(ids, texts, strict=True))]
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def cached_embeddings(rows, dataset_revision, config, directory, model_directory, *, cache_only=False):
    key = embedding_key(rows, dataset_revision, config)
    ids = [row.id for row in rows]
    path = directory / f"{key}.npz"

    def validate(vectors):
        if (
            vectors.shape != (len(rows), config["dimensions"])
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("向量快取的向量尺寸、型別或單位長度不符。")

    if path.is_file():
        try:
            archive = np.load(path, allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise TypeError("向量快取格式須為 NPZ。")
            with archive as cache:
                vectors = cache["vectors"]
                validate(vectors)
                if cache["ids"].tolist() != ids:
                    raise ValueError("向量快取的樣本 ID 或順序不符。")
                runtime = json.loads(cache["runtime"].item())
                if not isinstance(runtime, dict) or not all(runtime.get(k) for k in ("onnxruntime", "tokenizers")):
                    raise ValueError("向量快取缺少版本資料。")
            return vectors, key, runtime
        except (BadZipFile, EOFError, OSError, ValueError, KeyError, TypeError):
            if cache_only:
                raise ValueError("MiniLM 快取損毀，請先執行 scripts/06_run_minilm.py。")
            print(f"向量快取 {path} 無法使用，重新編碼。", flush=True)

    if cache_only:
        raise FileNotFoundError("缺少 MiniLM 快取，請先執行 scripts/06_run_minilm.py。")

    print(f"編碼 {len(rows):,} 筆句向量。", flush=True)
    vectors, runtime = encode([row.text for row in rows], config, model_directory)
    validate(vectors)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        pending = Path(temporary) / path.name
        np.savez(pending, ids=ids, vectors=vectors, runtime=json.dumps(runtime))
        pending.replace(path)
    return vectors, key, runtime


class EvaluationSet(NamedTuple):
    ids: list[str]
    indices: list[int]
    intents: list[str]
    domains: list[str]


def evaluation_sets(manifest, row_index, rows):
    """Align train and both evaluation sets with the shared MiniLM matrix."""
    test_ids = manifest["test_ids"]
    common_ids = manifest["common_ids"]
    test, common = set(test_ids), set(common_ids)
    if len(test) != len(test_ids) or len(common) != len(common_ids) or not common.issubset(test):
        raise ValueError(f"{manifest['split']} 的共同評估集與 Test ID 不一致。")

    train_ids = manifest["train_ids"]
    if not train_ids or len(set(train_ids)) != len(train_ids) or test.intersection(train_ids):
        raise ValueError(f"{manifest['split']} 的 Train ID 為空、重複或與 Test 重疊。")

    def aligned(ids):
        indices = [row_index[sample_id] for sample_id in ids]
        intents = [rows[i].intent for i in indices]
        domains = [rows[i].domain for i in indices]
        return EvaluationSet(ids, indices, intents, domains)

    try:
        train = [row_index[sample_id] for sample_id in train_ids]
        full = aligned(test_ids)
        shared = aligned(common_ids)
    except KeyError as error:
        raise ValueError(f"{manifest['split']} 包含資料集沒有的樣本 ID {error}。") from error
    if shared.intents != manifest["intents"] or shared.domains != manifest["domains"]:
        raise ValueError(f"{manifest['split']} 的共同評估集標籤與資料集不一致。")
    test_keys = {rows[i].text_key for i in full.indices}
    if any(rows[i].text_key in test_keys for i in train):
        raise ValueError(f"{manifest['split']} 的 Train 與 Test 有重複文字。")
    return train, {"common": shared, "full_test": full}
