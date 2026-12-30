"""Exercise the offline demo on synthetic local vectors without network access."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data_loader import Sample
from src.minilm import EvaluationSet


class RealDemoTests(unittest.TestCase):
    def test_same_evaluation_rows_escape_text_and_exclude_self(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            demo = runpy.run_path(str(scripts / "16_demo_real.py"))
        vectors = np.random.default_rng(42).normal(size=(56, 384))
        rows = [Sample(str(i), f"item <{i}>", str(i % 2), "test") for i in range(56)]
        indices = list(range(55, 39, -1))
        common = EvaluationSet([rows[i].id for i in indices], indices,
                               [rows[i].intent for i in indices], ["test"] * 16)
        scores = demo["compare"](vectors, list(range(40)), common, 3)
        for score, neighbors, hits in scores:
            self.assertEqual(set(neighbors), set(range(16)) - {3})
            self.assertAlmostEqual(score, 7 / 15)
            self.assertEqual(hits, 7)
        page = demo["render"](rows, common, 3, scores)
        self.assertIn("item &lt;52&gt;", page)
        self.assertIn("100.00%", page)
        self.assertNotIn("<52>", page)
        self.assertNotIn('href="#chart"', page)
        self.assertNotIn("<img", page)
        with_chart = demo["render"](rows, common, 3, scores, chart_png=b"png")
        self.assertIn('href="#chart"', with_chart)
        self.assertIn('id="chart"', with_chart)
        self.assertIn("data:image/png;base64,cG5n", with_chart)
