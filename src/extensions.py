"""Dense representation comparisons, with an inner holdout for reconstruction."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor

from .data_loader import sample_hash
from .metrics import semantic_scores
from .summary import summarize_method


def inner_split(train_rows, config):
    """Hold out whole normalized texts. Never use intent or domain labels."""
    fraction = config["validation_fraction"]
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction 須介於 0 和 1 之間。")
    keys = [r.text_key for r in train_rows]
    groups = sorted(set(keys), key=lambda key: sample_hash(config["validation_seed"], key))
    if len(groups) < 2:
        raise ValueError("內層切分需要至少兩組不同文字。")
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    held_out = set(groups[:count])
    mask = np.array([key in held_out for key in keys])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def train_encoder(train, validation, dimension, seed, config):
    """Minimize reconstruction error and retain only the best encoder."""
    if not 0 < dimension < train.shape[1]:
        raise ValueError("AE 瓶頸維度必須小於輸入維度。")
    if min(config["max_epochs"], config["patience"]) < 1:
        raise ValueError("訓練輪次與耐心值必須是正整數。")
    center = train.mean(axis=0)
    x = train - center
    valid = validation - center
    model = MLPRegressor(
        hidden_layer_sizes=(dimension,), activation="tanh", solver="adam", alpha=0,
        learning_rate_init=config["learning_rate"], batch_size=min(len(x), config["batch_size"]),
        random_state=np.random.RandomState(seed),
    )
    history = []
    best_loss = np.inf
    for epoch in range(1, config["max_epochs"] + 1):
        model.partial_fit(x, x)
        loss = float(np.mean((model.predict(valid) - valid) ** 2))
        if not np.isfinite(loss):
            raise ValueError("AE 驗證損失含非有限值。")
        history.append(loss)
        if loss < best_loss:
            weights = model.coefs_[0].copy()
            bias = model.intercepts_[0].copy()
            best_loss, best_epoch = loss, epoch
        elif epoch - best_epoch >= config["patience"]:
            break
    return (center, weights, bias), {"best_epoch": best_epoch, "validation_mse": history}


def encode_bottleneck(encoder, common):
    center, weights, bias = encoder
    return np.tanh((common - center) @ weights + bias)


def evaluate_split(train, common, train_rows, manifest, cfg, representation):
    """Use identical held-out queries for every method within one outer split."""
    def evaluate(vectors):
        if not np.isfinite(vectors).all():
            raise ValueError("降維結果含非有限值。")
        return semantic_scores(vectors, manifest["common_ids"], manifest["intents"],
                               manifest["domains"], cfg["neighbors"])

    if [row.id for row in train_rows] != manifest["train_ids"] or len(train_rows) != len(train):
        raise ValueError("訓練向量與索引未對齊。")
    dims = cfg["dimensions"]
    original = evaluate(common)
    result = {"key": manifest["key"], "n": len(common), "train_n": len(train),
              "original": original, "methods": {}}

    def record(method, runs):
        summary = summarize_method(runs, dims, original)
        result["methods"][method] = {"runs": runs, **summary}
        print(manifest["split"], representation, method, summary["status"], summary["d95"], flush=True)

    # One full SVD supplies every nested PCA projection and its whitened version.
    def linear(reference, name, whiten=False):
        pca = PCA(n_components=max(dims), svd_solver="full").fit(reference)
        for white in ([False, True] if whiten else [False]):
            pca.whiten = white
            coords = pca.transform(common)
            scores = {str(d): evaluate(coords[:, :d]) for d in dims}
            record("whiten" if white else name, [{"seed": None, "scores": scores}])

    linear(train, "pca", whiten=True)
    if representation == "minilm":
        settings = cfg["autoencoder"]
        fit, valid = inner_split(train_rows, settings)
        result["inner"] = {"train_n": len(fit), "validation_n": len(valid),
                           "validation_ids": [train_rows[i].id for i in valid]}
        x, validation = train[fit], train[valid]
        linear(x, "inner_pca")
        runs = []
        for seed in cfg["seeds"]:
            scores, histories = {}, {}
            for d in dims:
                encoder, histories[str(d)] = train_encoder(x, validation, d, seed, settings)
                scores[str(d)] = evaluate(encode_bottleneck(encoder, common))
                print(manifest["split"], "ae", seed, d, histories[str(d)]["best_epoch"], flush=True)
            runs.append({"seed": seed, "scores": scores, "training": histories})
        record("ae", runs)
    return result


def check_history(history, config):
    """Replay early stopping to reject both truncated and overlong histories."""
    losses = history["validation_mse"]
    if not losses or not all(type(v) in (float, int) and np.isfinite(v) and v >= 0 for v in losses):
        raise ValueError("AE 驗證紀錄缺漏或損失無效。")
    best_loss = np.inf
    stop = config["max_epochs"]
    for epoch, loss in enumerate(losses, 1):
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
        elif epoch - best_epoch >= config["patience"]:
            stop = min(stop, epoch)
            break
    if len(losses) != stop or history["best_epoch"] != best_epoch:
        raise ValueError("AE 驗證紀錄與最佳輪次或停止條件不符。")


def checked_curves(report, rep, cfg, manifests, rows):
    """Rebuild the summaries only from complete runs on the current sample IDs."""
    from .minilm import embedding_key
    from .summary import THRESHOLD, validate_grid

    validate_grid(cfg)
    dims = cfg["dimensions"]
    key = embedding_key(rows, cfg["dataset"]["revision"], cfg[rep])
    if (report["status"] != "complete" or report["representation"] != rep
            or report["config"] != cfg or report["threshold"] != THRESHOLD
            or report["embedding_key"] != key or report["splits"].keys() != manifests.keys()):
        raise ValueError(f"{rep} 的設定、向量版本或完成狀態不符。")
    methods = ["pca", "whiten"]
    if rep == "minilm":
        methods.extend(["inner_pca", "ae"])
    index = {row.id: row for row in rows}
    metrics = {f"purity@{k}" for k in cfg["neighbors"]} | {"domain_nmi", "domain_ari"}

    def check_scores(scores):
        if set(scores) != metrics or not all(
            type(v) in (float, int) and (-1 if k == "domain_ari" else 0) <= v <= 1
            for k, v in scores.items()
        ):
            raise ValueError("語意評估分數缺漏或超出範圍。")

    curves = {}
    for name, meta in manifests.items():
        split = report["splits"][name]
        if (split["key"] != meta["key"] or split["n"] != len(meta["common_ids"])
                or split["train_n"] != len(meta["train_ids"]) or set(split["methods"]) != set(methods)):
            raise ValueError(f"{rep} {name} 的索引或方法不符。")
        if rep == "minilm":
            train = [index[i] for i in meta["train_ids"]]
            fit, valid = inner_split(train, cfg["autoencoder"])
            if split["inner"] != {"train_n": len(fit), "validation_n": len(valid),
                                  "validation_ids": [train[i].id for i in valid]}:
                raise ValueError(f"{name} 的驗證集不符。")
        original = split["original"]
        check_scores(original)
        curves[name] = {}
        for method in methods:
            stored = split["methods"][method]
            runs = stored["runs"]
            expected = cfg["seeds"] if method == "ae" else [None]
            if [r["seed"] for r in runs] != expected:
                raise ValueError(f"{name} {method} 的種子不符。")
            for run in runs:
                if set(run["scores"]) != set(map(str, dims)):
                    raise ValueError(f"{name} {method} 的維度不符。")
                for d, scores in run["scores"].items():
                    check_scores(scores)
                    if method == "ae":
                        check_history(run["training"][d], cfg["autoencoder"])
            summary = summarize_method(runs, dims, original)
            if any(stored[field] != value for field, value in summary.items()):
                raise ValueError(f"{name} {method} 的彙整數據不符。")
            curves[name][method] = summary
    return curves
