"""Offline tests of the dense embedding extensions."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from sklearn.decomposition import PCA

from src.data_loader import Sample, demo_samples
from src.extensions import (
    check_history,
    encode_bottleneck,
    evaluate_split,
    inner_split,
    train_encoder,
)
from src.minilm import cached_embeddings, embedding_key, pool_tokens

ROOT = Path(__file__).resolve().parents[1]


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())

    def test_cls_ignores_other_tokens_and_cache_distinguishes_pooling_and_prefix(self):
        hidden = np.arange(12).reshape(2, 3, 2)
        mask = np.array([[1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(pool_tokens(hidden, mask, "cls"), hidden[:, 0])
        np.testing.assert_array_equal(pool_tokens(hidden, mask, "mean"), [[1, 2], [6, 7]])
        with self.assertRaises(ValueError):
            pool_tokens(hidden, mask, "other")
        rows = [Sample("x", "test", "a", "b")]
        config = self.cfg["bge"]
        keys = {embedding_key(rows, "1", c) for c in
                (config, {**config, "pooling": "mean"}, {**config, "prefix": "query: "})}
        self.assertEqual(len(keys), 3)

    def test_inner_split_keeps_normalized_duplicates_together(self):
        rows = [Sample(str(i), text, str(i), "a") for i, text in
                enumerate(["  Hello", "hello", "one", "two", "three"])]
        config = self.cfg["autoencoder"]
        def split(items):
            fit, valid = inner_split(items, config)
            self.assertEqual(sorted([*fit, *valid]), list(range(len(items))))
            keys = {items[i].text_key for i in valid}
            self.assertTrue(keys.isdisjoint(items[i].text_key for i in fit))
            return keys
        self.assertEqual(split(rows), split(rows[::-1]))
        with self.assertRaises(ValueError):
            inner_split(rows[:2], config)

    def test_early_stopping_restores_weights_and_centers_on_inner_train_only(self):
        x = np.array([[1., 0.], [3., 2.]])
        valid = np.array([[5., 4.]])
        with patch("src.extensions.MLPRegressor") as constructor:
            net = constructor.return_value
            net.coefs_ = [np.zeros((2, 1))]
            net.intercepts_ = [np.zeros(1)]
            def update(inputs, targets):
                np.testing.assert_array_equal(inputs, x - x.mean(axis=0))
                np.testing.assert_array_equal(targets, inputs)
                net.coefs_[0] += 1
            net.partial_fit.side_effect = update
            net.predict.side_effect = [np.full((1, 2), v) for v in [0, 3, 1, 1]]
            cfg = {**self.cfg["autoencoder"], "patience": 2}
            encoder, history = train_encoder(x, valid, 1, 11, cfg)
        self.assertEqual(history, {"best_epoch": 2, "validation_mse": [9., 0., 4., 4.]})
        np.testing.assert_allclose(encode_bottleneck(encoder, valid), np.tanh([[12.]]))
        np.testing.assert_array_equal(encoder[1], [[2], [2]])

    def test_validation_history_must_end_exactly_at_patience_or_epoch_limit(self):
        config = {"patience": 2, "max_epochs": 5}
        def check(losses):
            check_history({"best_epoch": 2, "validation_mse": losses}, config)
        check([3, 1, 2, 2])
        for losses in ([3, 1, 2], [3, 1, 2, 2, 2], [1, 2, 3], [3, 1, -1, 2]):
            with self.assertRaisesRegex(ValueError, "驗證紀錄"):
                check(losses)
        config["max_epochs"] = 3
        check([3, 1, 2])

    def test_nested_pca_and_whitening_use_train_only(self):
        rng = np.random.default_rng(2026)
        train = rng.normal(size=(24, 6))
        test = rng.normal(size=(18, 6)) + 2
        rows = [Sample(str(i), str(i), "intent", "domain") for i in range(len(train))]
        manifest = {"key": "k", "train_ids": [r.id for r in rows], "common_ids": list(range(18)),
                    "intents": [], "domains": [], "split": "A"}
        cfg = {**self.cfg, "dimensions": [2, 4]}
        scores = {"purity@15": 1., "domain_nmi": 1., "domain_ari": 1.}
        with patch("src.extensions.semantic_scores", return_value=scores) as evaluate:
            evaluate_split(train, test, rows, manifest, cfg, "bge")
        for i, white in enumerate([False, True]):
            for j, d in enumerate([2, 4]):
                expected = PCA(n_components=d, whiten=white, svd_solver="full").fit(train).transform(test)
                actual = evaluate.call_args_list[1 + i * 2 + j].args[0]
                np.testing.assert_allclose(actual, expected)

    def test_offline_grid_and_report_rejects_missing_seed_and_changed_split(self):
        cfg = self.cfg
        cfg["seeds"] = [11, 23]
        cfg["demo"]["dimensions"] = [2, 8]
        cfg["autoencoder"]["max_epochs"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "experiment.yaml"
            config.write_text(yaml.safe_dump(cfg))
            def run(name, *flags, check=True):
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / name), "--config", str(config),
                     "--work-dir", tmp, "--demo", *flags],
                    cwd=tmp, check=check, capture_output=True, text=True,
                )
            run("01_prepare_data.py")
            rows = demo_samples(cfg["splits"]["held_out"])
            for rep in ("minilm", "bge"):
                x = np.random.default_rng(12).normal(size=(len(rows), cfg[rep]["dimensions"])).astype("f")
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                with patch("src.minilm.encode", return_value=(x, {"onnxruntime": "1", "tokenizers": "2"})):
                    cached_embeddings(rows, "synthetic-v1", cfg[rep],
                                      root / "data/embeddings/demo" / rep, root)
                run("12_extensions.py", "--representation", rep)
            step = "13_extension_report.py"
            run(step)
            output = root / "outputs/demo/extensions"
            summary = json.loads((output / "summary.json").read_text())["results"]
            curves = summary["minilm"]["curves"]
            self.assertIsNotNone(curves["A"]["ae"]["by_dimension"]["2"]["purity@15"]["sd"])
            self.assertNotIn("ae", summary["bge"]["curves"]["A"])
            self.assertEqual(len(curves), 5)
            self.assertTrue((output / "retention.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("Inner PCA", (output / "tables.md").read_text())
            path = output / "minilm.json"
            report = json.loads(path.read_text())
            report["splits"]["B4"]["methods"]["ae"]["runs"].pop()
            path.write_text(json.dumps(report))
            self.assertIn("種子", run(step, check=False).stderr)
            report["splits"]["A"]["key"] = "stale"
            path.write_text(json.dumps(report))
            self.assertIn("索引", run(step, check=False).stderr)


if __name__ == "__main__":
    unittest.main()
