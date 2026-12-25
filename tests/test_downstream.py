"""Offline regression tests for Setting A retrieval and cost measurements."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import block_diag, csr_matrix
from sklearn.metrics.pairwise import euclidean_distances

from src.data_loader import sample_hash
from src.downstream import aggregate, classification_scores, storage_bytes, timed
from src.metrics import exact_neighbors

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_exact_search_matches_full_sort_including_boundary_ties(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 3, size=(133, 3)).astype(float)
        ids = [str(i) for i in range(len(x))]
        order = sorted(range(len(x)), key=lambda i: sample_hash(42, ids[i]))
        distances = euclidean_distances(x, squared=True)
        np.fill_diagonal(distances, np.inf)
        expected = [sorted(order, key=row.__getitem__)[:15] for row in distances]
        for matrix in (x, csr_matrix(x)):
            np.testing.assert_array_equal(exact_neighbors(matrix, ids, 15), expected)
        with self.assertRaises(ValueError):
            exact_neighbors(x, ["dup"] * len(x), 1)

    def test_disjoint_unit_vectors_use_hash_order_for_both_search_modes(self):
        rows = [csr_matrix(np.ones((1, d)) / np.sqrt(d)) for d in range(1, 21)]
        x = block_diag(rows, format="csr")
        ids = [str(i) for i in range(20)]
        order = sorted(range(20), key=lambda i: sample_hash(42, ids[i]))
        expected = [[j for j in order if j != i][:15] for i in range(20)]
        np.testing.assert_array_equal(exact_neighbors(x, ids, 15), expected)
        np.testing.assert_array_equal(exact_neighbors(x[1:], ids[1:], 15, queries=x[:1]) + 1,
                                      [expected[0]])
        # Non-unit lengths still matter even when all dot products are zero.
        scaled = x.multiply(np.arange(1, 21)[:, None]).tocsr()
        np.testing.assert_array_equal(exact_neighbors(scaled, ids, 3)[0], [1, 2, 3])

    def test_train_queries_vote_only_among_tied_winners(self):
        train = np.arange(5, dtype=float)[:, None]
        # First overall is c. b and a tie at k=5, but b is nearer.
        scores = classification_scores(train, train[:1], list("12345"), list("cbaba"),
                                       ["b"], [1, 5])
        self.assertEqual(scores, {"accuracy@1": 0.0, "accuracy@5": 1.0})
        identical = np.zeros((5, 1))
        ids = list("abcde")
        nearest = exact_neighbors(identical, ids, 5, queries=identical[:1])
        self.assertEqual(nearest[0].tolist(), sorted(range(5), key=lambda i: sample_hash(42, ids[i])))
        with self.assertRaises(ValueError):
            classification_scores(train, train, ids, [], ids, [1])

    def test_storage_and_warmup(self):
        dense = np.eye(4, dtype=np.float32)
        sparse = csr_matrix(dense)
        self.assertEqual(storage_bytes(dense), 64)
        self.assertEqual(storage_bytes(sparse), 16 + 4 * 4 + 5 * 4)
        operation = Mock(side_effect=range(4))
        with patch("src.downstream.perf_counter", side_effect=[1, 4, 5, 6, 7, 9]):
            self.assertEqual(timed(operation), (3, 2))
        self.assertEqual(operation.call_count, 4)

    def test_mapping_and_clustering_have_distinct_replicate_counts(self):
        runs = [{"scores": {"accuracy": 0.75}, "clustering": {
            "11": {"ari": 0.2, "silhouette": None},
            "23": {"ari": 0.6, "silhouette": 0.1},
        }}]
        result = aggregate(runs)
        self.assertIsNone(result["accuracy"]["sd"])
        self.assertAlmostEqual(result["ari"]["mean"], 0.4)
        self.assertAlmostEqual(result["ari"]["sd"], np.sqrt(0.08))
        self.assertIsNone(result["silhouette"])

    def test_demo_runs_without_saved_projections_and_rejects_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(script, *args):
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / script), "--demo", "--work-dir", tmp, *args],
                    cwd=tmp, capture_output=True, text=True, check=False,
                )

            run("01_prepare_data.py").check_returncode()
            failed = run("10_benchmark.py", "--split", "B1")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Setting A", failed.stderr)
            run("10_benchmark.py").check_returncode()
            path = Path(tmp) / "outputs/demo/A/benchmark.json"
            report = json.loads(path.read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(set(report["results"]), {"original", "svd-16", "svd-32", "rp-16", "rp-32"})
            original = report["results"]["original"]
            self.assertEqual(len(original["runs"]), 1)
            self.assertEqual(set(original["runs"][0]["clustering"]), {"11", "23", "42"})
            self.assertNotIn("fit_s", original["summary"])
            projection = report["results"]["svd-16"]
            self.assertEqual([r["seed"] for r in projection["runs"]], [11, 23, 42])
            for field in ("accuracy@5", "accuracy@15", "purity@15", "nmi", "fit_s",
                          "transform_s", "cluster_s", "query_s", "bytes"):
                self.assertGreaterEqual(projection["summary"][field]["mean"], 0)

            def tables():
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts/11_benchmark_tables.py"), str(path)],
                    cwd=tmp, capture_output=True, text=True, check=False,
                )

            output = tables()
            output.check_returncode()
            self.assertIn("TF-IDF 品質", output.stdout)
            self.assertIn("查詢 (ms)", output.stdout)
            original["runs"][0]["clustering"].pop("23")
            path.write_text(json.dumps(report))
            self.assertIn("分群種子", tables().stderr)
            report["status"] = "running"
            path.write_text(json.dumps(report))
            self.assertIn("已完成", tables().stderr)


if __name__ == "__main__":
    unittest.main()
