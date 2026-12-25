"""Offline tests for the supplementary CLINC150 analysis."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from scipy.sparse import csr_matrix

from src.data_loader import demo_samples, sample_hash
from src.domain_diagnostics import (
    center_clusters,
    center_neighbors,
    chance_rate,
    cluster_purity,
    sentence_trials,
    summarize,
)
from src.metrics import domain_alignment, intent_centers
from src.minilm import cached_embeddings

ROOT = Path(__file__).resolve().parents[1]


class DomainTests(unittest.TestCase):
    def test_cluster_purity_is_weighted_and_invariant_to_cluster_numbers(self):
        for pred in ([1, 1, 1, 1, 0], [3, 3, 3, 3, 7]):
            self.assertEqual(cluster_purity(list("aaabb"), pred), 4 / 5)

    def test_same_partition_scored_twice_without_refitting(self):
        with patch("src.domain_diagnostics.KMeans") as kmeans:
            kmeans.return_value.fit_predict.side_effect = [
                np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3])
            ]
            result = sentence_trials(np.eye(4), list("abcd"), list("xxyy"), [11], 10)
            self.assertEqual(kmeans.return_value.fit_predict.call_count, 2)
            self.assertEqual(result["domain"][0]["scores"]["domain"]["purity"], 1)
            self.assertEqual(result["domain"][0]["scores"]["intent"]["purity"], 0.5)

    def test_center_linkage_matches_core_and_checks_domain_mapping(self):
        intents, domains = list("aabbccddee"), list("xxxxyyyyyy")
        x = np.repeat([[1.], [2.], [8.], [9.], [10.]], 2, axis=0)
        for matrix in (x, csr_matrix(x)):
            centers, names, targets = intent_centers(matrix, intents, domains)
            self.assertEqual(list(names), list("abcde"))
            groups = center_clusters(centers, targets)
            core = domain_alignment(matrix, intents, domains)
            for field in ("nmi", "ari"):
                self.assertEqual(core["domain_" + field], groups["average"][field])
            self.assertEqual(groups["ward"]["sizes"], [3, 2])
        with self.assertRaisesRegex(ValueError, "多個領域"):
            intent_centers(x, intents, list("xxxyyyyyyy"))

    def test_center_ties_self_exclusion_and_unbalanced_random_expectation(self):
        names = list("abcdefgh")
        labels = list("aaabbbbb")
        order = sorted(range(8), key=lambda i: sample_hash(42, names[i]))
        for indices in [list(range(8)), list(reversed(range(8)))]:
            result = center_neighbors(np.zeros((8, 2)), [names[i] for i in indices],
                                      [labels[i] for i in indices])
            for k in (1, 5):
                expected = sum(labels[j] == labels[i] for i in order
                               for j in [v for v in order if v != i][:k]) / (8 * k)
                self.assertEqual(result[f"same@{k}"], expected)
            self.assertEqual(result["chance"], (3 * 2 + 5 * 4) / (8 * 7))
        self.assertAlmostEqual(chance_rate(np.repeat(range(10), 15)), 14 / 149)
        self.assertAlmostEqual(chance_rate(np.repeat(range(3), 15)), 14 / 44)

    def test_offline_end_to_end_grid_deltas_and_rejections(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
            cfg["seeds"] = [11, 23]
            cfg["downstream"]["n_init"] = 1
            path = root / "cfg.yaml"
            path.write_text(yaml.safe_dump(cfg))

            def run(script):
                subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config",
                                str(path), "--work-dir", temporary, "--demo"],
                               cwd=temporary, capture_output=True, text=True, check=True)

            run("01_prepare_data.py")
            rows = demo_samples(cfg["splits"]["held_out"])
            for rep in ("minilm", "bge"):
                v = np.random.default_rng(42).normal(size=(len(rows), cfg[rep]["dimensions"])).astype("f")
                v /= np.linalg.norm(v, axis=1, keepdims=True)
                with patch("src.minilm.encode", return_value=(v, {"onnxruntime": "1", "tokenizers": "1"})):
                    cached_embeddings(rows, "synthetic-v1", cfg[rep],
                                      root / "data/embeddings/demo" / rep, root)
            run("14_domain_diagnostics.py")
            run("15_domain_report.py")
            output = root / "outputs/demo/domain-diagnostics"
            raw = json.loads((output / "runs.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(raw["status"], "complete")
            self.assertEqual(len(summary["kmeans"]), 5)
            self.assertEqual(len(summary["splits"]), 5)
            self.assertIn("S3", (output / "tables.md").read_text())
            for name in ("linkage", "neighbors"):
                self.assertTrue((output / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
            deltas = []
            for split in cfg["splits"]["held_out"]:
                settings = raw["splits"][split]["settings"]
                self.assertNotIn("kmeans", settings["tfidf"])
                original, pca = settings["minilm"], settings["minilm-pca32"]
                out = summary["splits"][split]["minilm-pca32"]
                deltas.append(pca["neighbors"]["same@5"] - original["neighbors"]["same@5"])
                self.assertAlmostEqual(out["local"]["delta@5"], deltas[-1])
                self.assertAlmostEqual(out["clusters"]["ward"]["delta"]["ari"],
                                       pca["clusters"]["ward"]["ari"] - original["clusters"]["ward"]["ari"])
                self.assertAlmostEqual(out["ward_minus_average"]["nmi"],
                                       pca["clusters"]["ward"]["nmi"] - pca["clusters"]["average"]["nmi"])
            self.assertAlmostEqual(summary["held_out_mean"]["minilm-pca32"]["delta@5"], np.mean(deltas))
            manifests = {name: json.loads((root / f"data/splits/demo/{name}.json").read_text())
                         for name in summary["splits"]}
            for damage, error in [
                (lambda r: r["splits"].pop("B1"), "切分"),
                (lambda r: r["splits"]["A"].update(key="stale"), "索引"),
                (lambda r: r["splits"]["A"]["settings"]["bge"]["kmeans"]["domain"].pop(), "種子"),
                (lambda r: r["embeddings"]["minilm"].update(key="wrong"), "快取鍵"),
                (lambda r: r.update(status="failed"), "完成"),
            ]:
                bad = copy.deepcopy(raw)
                damage(bad)
                with self.assertRaisesRegex(ValueError, error):
                    summarize(bad, raw["config"], manifests, rows)


if __name__ == "__main__":
    unittest.main()
