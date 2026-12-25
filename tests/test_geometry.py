"""Setting C geometry and reuse of projected coordinates."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import block_diag, csr_matrix, load_npz
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

from src.data_loader import sample_hash
from src.geometry import Geometry, geometry_indices

ROOT = Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def test_matches_independent_references_in_both_directions(self):
        rng = np.random.default_rng(24)
        x, y = rng.normal(size=(45, 9)), rng.normal(size=(45, 3))
        g = Geometry(csr_matrix(x), np.arange(45), np.arange(45) % 3)
        for metric in ("trustworthiness", "continuity", "spearman"):
            self.assertAlmostEqual(g.original[metric], 1)
            self.assertAlmostEqual(g.evaluate(x)[metric], 1)
        scores = g.evaluate(y)
        self.assertAlmostEqual(scores["trustworthiness"], trustworthiness(x, y, n_neighbors=15))
        self.assertAlmostEqual(scores["continuity"], trustworthiness(y, x, n_neighbors=15))
        self.assertAlmostEqual(scores["spearman"], spearmanr(pdist(x), pdist(y)).statistic)

    def test_ratio_excludes_same_intent_and_uses_average_pair_ranks(self):
        x = np.array([0., 0., 2., 4., 6.])[:, None]
        g = Geometry(x, list("aabcd"), list("11122"), k=1)
        # Cross distances 4,6,4,6,2,4 versus within distances 2,2,2.
        self.assertAlmostEqual(g.original["distance_ratio"], (26 / 6) / 2)
        y = np.array([1., 2., 1., 3., 5.])[:, None]
        self.assertAlmostEqual(g.evaluate(y)["spearman"], spearmanr(pdist(x), pdist(y)).statistic)
        collapsed = g.evaluate(np.zeros_like(x))
        self.assertIsNone(collapsed["spearman"])
        self.assertIsNone(collapsed["distance_ratio"])

    def test_disjoint_unit_rows_are_tied_even_with_different_sparsity(self):
        rows = [csr_matrix(np.ones((1, d)) / np.sqrt(d)) for d in range(1, 6)]
        x = block_diag(rows, format="csr")
        g = Geometry(x, np.arange(5), np.arange(5) % 2, k=1)
        self.assertIsNone(g.original["spearman"])
        self.assertEqual(g.original["distance_ratio"], 1)
        np.testing.assert_array_equal(g.nearest[:, 0], [1, 0, 0, 0, 0])

    def test_duplicate_nonzero_rows_have_zero_distance(self):
        x = np.tile(np.random.default_rng(23).normal(size=2), (45, 1))
        domains = np.arange(45) >= 22
        for matrix in (x, csr_matrix(x)):
            g = Geometry(matrix, np.arange(45), domains)
            self.assertIsNone(g.original["spearman"])
            self.assertIsNone(g.original["distance_ratio"])
        x[22:] += 10
        self.assertIsNone(g.evaluate(x)["distance_ratio"])

    def test_indices_use_hash_order_and_reject_duplicate_or_missing_rows(self):
        ids = ["x", "y", "z", "w"]
        meta = {"common_ids": ids, "geometry_ids": ["y", "z", "x"]}
        expected = sorted(ids[:3], key=lambda key: sample_hash(42, key))
        for order in [ids, ids[::-1]]:
            meta["common_ids"] = order
            self.assertEqual([order[i] for i in geometry_indices(meta)], expected)
        for invalid in [["x", "x"], ["unknown"]]:
            with self.assertRaisesRegex(ValueError, "ID"):
                geometry_indices({**meta, "geometry_ids": invalid})
        with self.assertRaisesRegex(ValueError, "k"):
            Geometry(np.zeros((30, 2)), ["a"] * 30, ["b"] * 30)

    def test_cli_subsets_the_common_projections_and_checks_all_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
            cfg["seeds"] = [11, 23]
            cfg["demo"]["dimensions"] = [2]
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))

            def run(step, *flags, check=True):
                script = next((ROOT / "scripts").glob(f"{step:02}_*.py"))
                return subprocess.run(
                    [sys.executable, str(script), "--demo", "--work-dir", tmp, "--config",
                     str(config), *flags], check=check, capture_output=True, text=True, cwd=tmp,
                )

            run(1)
            run(2)
            self.assertIn("svd-23", run(7, check=False).stderr)
            run(2, "--seed", "23")
            run(7)
            out = root / "outputs/demo/A"
            result = json.loads((out / "geometry/svd.json").read_text())
            meta = json.loads((root / "data/splits/demo/A.json").read_text())
            indices = geometry_indices(meta)
            common = load_npz(root / "data/embeddings/demo" / meta["key"] / "common.npz")
            g = Geometry(common[indices], np.asarray(meta["intents"])[indices],
                         np.asarray(meta["domains"])[indices])
            self.assertEqual(result["geometry_n"], 80)
            self.assertEqual(result["n"], 120)
            self.assertEqual(set(result["scores"]["2"]), {"svd-11", "svd-23"})
            self.assertIsNotNone(result["by_dimension"]["2"]["trustworthiness"]["sd"])
            path = out / "svd-11/d2.npy"
            expected = g.evaluate(np.load(path)[indices])
            self.assertEqual(result["scores"]["2"]["svd-11"], expected)
            np.save(path, np.zeros((120, 2)))
            self.assertIn("SHA-256", run(7, check=False).stderr)
            np.save(path, np.zeros((80, 2)))
            metadata = path.parent / "reduction.json"
            run_info = json.loads(metadata.read_text())
            run_info["projection_sha256"]["2"] = hashlib.sha256(path.read_bytes()).hexdigest()
            metadata.write_text(json.dumps(run_info))
            self.assertIn("投影維度", run(7, check=False).stderr)
