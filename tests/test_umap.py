"""Optional UMAP runs should not change the offline baseline workflow."""

import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import csr_matrix

from src.reducers import UMAP_PACKAGES, project, umap_params
from src.summary import method_seeds, run_label, summarize, summarize_held_out


class UmapTests(unittest.TestCase):
    def test_fixed_seed_train_only_fit_and_transform(self):
        for matrix in (np.asarray, csr_matrix):
            train = matrix(np.ones((25, 5)))
            common = matrix(np.zeros((7, 5)))
            module = Mock()
            reducer = module.UMAP.return_value
            reducer.transform.return_value = np.zeros((7, 2))
            with patch.dict(sys.modules, umap=module):
                result = project(train, common, "umap", 2, 23)
                self.assertEqual(result.shape, (7, 2))
                module.UMAP.assert_called_once_with(
                    n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine",
                    output_metric="euclidean", random_state=23, transform_seed=23,
                    n_jobs=1, compatibility_layout=True,
                )
                reducer.fit.assert_called_once_with(train)
                reducer.transform.assert_called_once_with(common)
                reducer.transform.return_value[0, 0] = np.nan
                with self.assertRaisesRegex(ValueError, "非有限值"):
                    project(train, common, "umap", 2, 23)

    def setUp(self):
        self.cfg = {"seeds": [11, 23], "dimensions": [2], "neighbors": [15], "minilm": {}}
        self.meta = {"key": "k", "split": "B1", "revision": "r", "common_ids": list(range(40)),
                     "tfidf": {}, "coverage": 1.0}
        self.runs = {}
        scores = {"purity@15": 0.8, "domain_ari": 0.2, "domain_nmi": 0.3}
        for method, seeds in method_seeds("minilm", self.cfg["seeds"], True).items():
            for seed in seeds:
                run = {
                    "key": "k", "split": "B1", "revision": "r", "n": 40, "method": method,
                    "seed": seed, "sklearn": "test", "representation": "minilm", "minilm": {},
                    "embedding_key": "same", "embedding_runtime": {"onnxruntime": "a", "tokenizers": "b"},
                    "status": "complete", "dimensions": [2], "neighbors": [15],
                    "scores": {"original": scores, "2": scores},
                }
                if method == "umap":
                    run.update(umap_params=umap_params(seed), umap_runtime=dict.fromkeys(UMAP_PACKAGES, "1"))
                self.runs[run_label(method, seed)] = run

    def summarize(self):
        return summarize(self.runs, self.meta, self.cfg, "minilm", include_umap=True)

    def test_optional_comparison_and_held_out_consistency(self):
        baseline = summarize(self.runs, self.meta, self.cfg, "minilm")
        self.assertNotIn("umap", baseline["methods"])
        report = self.summarize()
        self.assertEqual(report["methods"]["umap"]["d95"], 2)
        splits = {"B1": report, "B2": {**report, "split": "B2"}}
        groups = {"B1": ["one"], "B2": ["two"]}
        cross = summarize_held_out(splits, groups)
        self.assertEqual(cross["equal_weight_mean"]["by_method"]["umap"]["2"]["retention"], 1)
        splits["B2"]["umap_runtime"] = {}
        with self.assertRaisesRegex(ValueError, "umap_runtime"):
            summarize_held_out(splits, groups)
        splits["B2"] = baseline
        with self.assertRaisesRegex(ValueError, "降維方法"):
            summarize_held_out(splits, groups)

    def test_reject_incomplete_or_inconsistent_umap_results(self):
        run = self.runs.pop("umap-23")
        with self.assertRaisesRegex(ValueError, "umap-23"):
            self.summarize()
        for key, value in [
            ("umap_params", {**run["umap_params"], "transform_seed": 11}),
            ("umap_params", {**run["umap_params"], "metric": "euclidean"}),
            ("umap_runtime", {**run["umap_runtime"], "numba": "other"}),
            ("umap_runtime", {}),
        ]:
            self.runs["umap-23"] = {**run, key: value}
            with self.assertRaisesRegex(ValueError, key):
                self.summarize()
