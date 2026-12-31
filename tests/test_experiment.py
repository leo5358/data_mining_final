"""Offline checks for the report-only grid and checkpoint semantics."""

import io
import runpy
import sys
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import yaml
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import euclidean_distances

from src.metrics import neighborhood_purity
from src.summary import method_seeds, summarize_method

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    experiment = runpy.run_path(str(ROOT / "scripts/17_experiment.py"))


class ReportExperimentTests(unittest.TestCase):
    def test_report_grid(self):
        cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
        self.assertEqual(cfg["dimensions"], [2, 8, 16, 32, 64, 128])
        self.assertEqual(cfg["seeds"], [11, 23, 42])
        self.assertEqual(list(cfg["splits"]["held_out"]), ["B1", "B2", "B3", "B4"])
        for rep, linear in (("minilm", "pca"), ("tfidf", "svd")):
            plan = method_seeds(rep, cfg["seeds"], include_umap=True)
            self.assertEqual(plan, {linear: [None] if rep == "minilm" else cfg["seeds"],
                                    "rp": cfg["seeds"], "umap": cfg["seeds"]})

    def test_old_sparse_distance_is_opt_in(self):
        matrix = csr_matrix(np.eye(4))
        with patch("src.metrics.euclidean_distances", wraps=euclidean_distances) as distances:
            neighborhood_purity(matrix, list("abcd"), list("aabb"), [2])
            distances.assert_not_called()
            neighborhood_purity(matrix, list("abcd"), list("aabb"), [2], legacy_tfidf=True)
            distances.assert_called_once()

    def test_average_over_seeds_then_over_relative_retention(self):
        def split(baseline, values):
            runs = [{"scores": {"8": {"purity@15": value}}} for value in values]
            result = summarize_method(runs, [8], {"purity@15": baseline})
            return {"methods": {"pca": result}}

        splits = {"A": split(.8, [.74, .78]), "B1": split(.9, [.45]), "B2": split(.5, [.5])}
        curves = experiment["curves"](splits, [8])
        self.assertAlmostEqual(curves["A"]["pca"][0], .95)
        self.assertEqual(splits["A"]["methods"]["pca"]["d95"], 8)
        self.assertEqual(curves["B"]["pca"], [.75])
        splits["B1"] = split(0, [.1])
        self.assertEqual(experiment["curves"](splits, [8])["B"]["pca"], [None])

    def test_interruption_resume_and_settings_change(self):
        evaluate = experiment["evaluate"]
        meta = {"key": "data", "common_ids": list(range(16)), "intents": ["a"] * 16}
        vectors = np.ones((16, 2))
        projection = Mock(side_effect=[vectors, RuntimeError("interrupted")], return_value=vectors)
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict(evaluate.__globals__, prepared=lambda args: (meta, None),
                       input_vectors=lambda *args: (vectors, vectors, {}), project=projection),
        ):
            args = Namespace(representation="minilm", split="A", versions={}, output=Path(tmp),
                             cfg={"dimensions": [2], "seeds": [11]})
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                evaluate(args)
            projection.side_effect = None
            projection.reset_mock()
            result = evaluate(args)
            self.assertEqual([c.args[2] for c in projection.call_args_list], ["rp", "umap"])
            self.assertEqual(result["methods"]["pca"]["d95"], 2)
            projection.reset_mock()
            self.assertEqual(evaluate(args), result)
            projection.assert_not_called()
            meta["key"] = "different-data"
            evaluate(args)
            self.assertEqual(projection.call_count, 3)
