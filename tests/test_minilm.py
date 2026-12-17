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

from src.data_loader import Sample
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
            with patch("src.minilm.urlopen", return_value=io.BytesIO(b"truncated")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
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
