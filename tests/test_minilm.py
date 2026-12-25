"""Offline checks for MiniLM cache reuse and split alignment."""

import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from sklearn.decomposition import PCA

from src.data_loader import Sample, demo_samples
from src.embeddings import manifest_key
from src.minilm import cached_embeddings, model_file

ROOT = Path(__file__).resolve().parents[1]


class MiniLMTests(unittest.TestCase):
    def test_cache_reuses_aligned_vectors_and_invalidates_changed_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rows = [Sample("one", "first", "intent", "domain"), Sample("two", "second", "intent", "domain")]
            config = {"dimensions": 2}
            vectors = np.eye(2, dtype=np.float32)
            runtime = {"onnxruntime": "test", "tokenizers": "test"}
            with patch("src.minilm.encode", return_value=(vectors, runtime)) as encode:
                with self.assertRaises(FileNotFoundError):
                    cached_embeddings(rows, "rev", config, directory, directory, cache_only=True)
                encode.assert_not_called()
                result, key, _ = cached_embeddings(rows, "rev", config, directory, directory)
                hit, same_key, metadata = cached_embeddings(rows, "rev", config, directory, directory)
                self.assertEqual(key, same_key)
                self.assertEqual(metadata, runtime)
                self.assertEqual(encode.call_count, 1)
                np.testing.assert_array_equal(result, hit)

                rows[0] = Sample("one", "edited", "intent", "domain")
                _, changed_key, _ = cached_embeddings(rows, "rev", config, directory, directory)
                self.assertNotEqual(changed_key, key)
                self.assertEqual(encode.call_count, 2)

                (directory / f"{changed_key}.npz").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "快取損毀"):
                    cached_embeddings(rows, "rev", config, directory, directory, cache_only=True)
                recovered, _, _ = cached_embeddings(rows, "rev", config, directory, directory)
                self.assertEqual(encode.call_count, 3)
                np.testing.assert_array_equal(recovered, vectors)

    def test_model_file_only_publishes_a_verified_download(self):
        payload = b"model artifact"
        config = {
            "model": "owner/model", "revision": "revision", "sha256": {"onnx/model.onnx": sha256(payload).hexdigest()}
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (
                patch("src.minilm.urlopen", return_value=io.BytesIO(b"truncated")),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                model_file(directory, config, "onnx/model.onnx")
            self.assertFalse((directory / "revision/model.onnx").exists())

            with patch("src.minilm.urlopen", return_value=io.BytesIO(payload)) as download:
                path = model_file(directory, config, "onnx/model.onnx")
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(model_file(directory, config, "onnx/model.onnx"), path)
                download.assert_called_once_with(
                    "https://huggingface.co/owner/model/resolve/revision/onnx/model.onnx", timeout=60
                )

    def test_baseline_uses_prepared_test_and_common_ids_for_all_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            scripts = ROOT / "scripts"
            flags = ["--demo", "--work-dir", temporary]
            subprocess.run([sys.executable, str(scripts / "01_prepare_data.py"), *flags],
                           check=True, capture_output=True, text=True)
            manifest = directory / "data/splits/demo/B2.json"
            prepared = json.loads(manifest.read_text())
            # Simulate one TF-IDF zero row while preserving the manifest's label alignment.
            for field in ("common_ids", "intents", "domains"):
                prepared[field].pop(0)

            def fake_encode(texts, config, _):
                vectors = np.zeros((len(texts), config["dimensions"]), dtype=np.float32)
                features = [int(text.split()[-1]) for text in texts]
                vectors[np.arange(len(texts)), features] = 1
                return vectors, {"onnxruntime": "test", "tokenizers": "test"}

            script = str(scripts / "06_run_minilm.py")
            with (
                patch.object(sys, "path", [str(scripts), *sys.path]),
                patch.object(sys, "argv", [script, *flags]),
                patch("src.minilm.encode", side_effect=fake_encode) as encode,
                redirect_stdout(io.StringIO()),
            ):
                manifest.write_text(json.dumps(prepared))
                with self.assertRaisesRegex(SystemExit, "樣本索引雜湊不符"):
                    runpy.run_path(script, run_name="__main__")
                encode.assert_not_called()

                prepared["key"] = manifest_key(prepared)
                manifest.write_text(json.dumps(prepared))
                runpy.run_path(script, run_name="__main__")
                encode.assert_called_once()

            report = json.loads((directory / "outputs/demo/minilm/original.json").read_text())
            self.assertEqual(set(report["splits"]), {"A", "B1", "B2", "B3", "B4"})
            self.assertEqual(report["splits"]["A"]["common"], report["splits"]["A"]["full_test"])
            self.assertEqual(report["splits"]["B2"]["common"]["n"], len(prepared["common_ids"]))
            self.assertEqual(report["splits"]["B2"]["full_test"]["n"], len(prepared["test_ids"]))


class MiniLMReductionTests(unittest.TestCase):
    def test_reduction_uses_train_and_common_ids_and_reuses_one_pca_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
            cfg["minilm"]["dimensions"] = 40
            cfg["seeds"] = [11, 23]
            config = root / "custom.yaml"
            config.write_text(yaml.safe_dump(cfg))

            def run(script, *flags, check=True):
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / script), "--demo",
                     "--config", str(config), "--work-dir", temporary, *flags],
                    check=check, cwd=temporary, capture_output=True, text=True,
                )

            run("01_prepare_data.py")
            rows = demo_samples(cfg["splits"]["held_out"])
            data = root / "data"
            manifest = data / "splits/demo/A.json"
            meta = json.loads(manifest.read_text())
            for field in ("common_ids", "intents", "domains"):
                meta[field].pop(0)
                meta[field].reverse()
            meta["key"] = manifest_key(meta)
            manifest.write_text(json.dumps(meta))

            x = np.random.default_rng(12).normal(size=(len(rows), 40)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            runtime = {"onnxruntime": "test", "tokenizers": "test"}
            with patch("src.minilm.encode", return_value=(x, runtime)):
                _, key, _ = cached_embeddings(
                    rows, meta["revision"], cfg["minilm"], data / "embeddings/demo/minilm", data
                )

            flags = ["--representation", "minilm"]
            step = "05_summarize.py"
            run(step, *flags, "--run-missing")
            out = root / "outputs/demo/minilm/A"
            self.assertFalse((root / "outputs/demo/A").exists())
            self.assertEqual([p.name for p in out.glob("pca*")], ["pca"])
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["embedding_key"], key)
            self.assertEqual(report["n"], len(meta["common_ids"]))
            self.assertEqual(set(report["methods"]), {"pca", "rp"})
            self.assertIsNone(report["methods"]["pca"]["by_dimension"]["8"]["purity@15"]["sd"])
            self.assertIsNotNone(report["methods"]["rp"]["by_dimension"]["8"]["purity@15"]["sd"])
            index = {row.id: i for i, row in enumerate(rows)}
            train = x[[index[i] for i in meta["train_ids"]]]
            common = x[[index[i] for i in meta["common_ids"]]]
            expected = PCA(n_components=8, svd_solver="full").fit(train).transform(common)
            np.testing.assert_allclose(np.load(out / "pca/d8.npy"), expected, atol=1e-5)

            run("03_run_downstream.py", *flags)
            run("04_plot_figures.py", *flags)
            run("09_label_silhouette.py", *flags)
            silhouette = json.loads((out / "label_silhouette.json").read_text())
            self.assertEqual(silhouette["n"], len(common))
            self.assertEqual(silhouette["embedding_key"], key)
            self.assertIsNone(silhouette["methods"]["pca"]["by_dimension"]["2"]["domain"]["sd"])
            self.assertEqual(set(silhouette["methods"]["rp"]["scores"]["2"]), {"rp-11", "rp-23"})
            downstream = json.loads((out / "pca/downstream.json").read_text())
            self.assertEqual(downstream["embedding_key"], key)
            self.assertEqual(downstream["seed"], 11)
            self.assertTrue((out / "pca/structure.png").exists())
            self.assertNotEqual(run("02_run_reduction.py", *flags, "--seed", "11", check=False).returncode, 0)
            self.assertNotEqual(run("02_run_reduction.py", "--method", "pca", check=False).returncode, 0)

            path = out / "rp-23/reduction.json"
            result = json.loads(path.read_text())
            for field, value in (("representation", "tfidf"), ("minilm", {}), ("embedding_key", "stale")):
                path.write_text(json.dumps({**result, field: value}))
                rejected = run(step, *flags, "--run-missing", check=False)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(field, rejected.stderr)
                rejected = run("09_label_silhouette.py", *flags, check=False)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(field, rejected.stderr)
