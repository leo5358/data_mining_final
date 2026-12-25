"""Offline checks for the data and evaluation invariants in PLAN.md."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix
from sklearn.metrics import silhouette_score

from src.data_loader import (
    Sample,
    demo_samples,
    load_clinc,
    split_samples,
    stratified_ids,
)
from src.embeddings import prepare_tfidf
from src.metrics import domain_alignment, label_silhouettes, neighborhood_purity
from src.reducers import project

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
        self.splits = self.cfg["splits"]
        self.splits.update(test_per_intent=6, geometry_per_intent=4)

    def test_split_a_is_stable_and_keeps_duplicates_in_train(self):
        rows = demo_samples(self.splits["held_out"])
        rows.append(Sample("copy", "  " + rows[0].text.upper(), rows[0].intent, rows[0].domain))
        train, test = split_samples(rows, "A", self.splits)
        _, permuted = split_samples(rows[::-1], "A", self.splits)
        self.assertEqual({r.id for r in test}, {r.id for r in permuted})
        self.assertEqual(len(test), 120)
        self.assertIn(rows[0], train)
        self.assertIn(rows[-1], train)

    def test_unseen_domains_drop_train_copy_only(self):
        rows = demo_samples(self.splits["held_out"])
        rows.append(Sample("copy", rows[0].text, "other", "meta"))
        train, test = split_samples(rows, "B1", self.splits)
        self.assertIn(rows[0], test)
        self.assertNotIn(rows[-1], train + test)
        for field in ("domain", "intent", "text_key", "id"):
            self.assertTrue(
                {getattr(r, field) for r in test}.isdisjoint(getattr(r, field) for r in train)
            )

    def test_zero_vectors_and_c_use_test_only(self):
        train = [Sample("a", "train words", "a", "home")]
        test = [Sample("b", "unseen", "b", "work"), Sample("c", "words", "b", "work")]
        self.splits["geometry_per_intent"] = 1
        train_x, common_x, meta = prepare_tfidf(train, test, self.cfg)
        self.assertEqual(train_x.shape, (1, 3))
        self.assertEqual(common_x.shape, (1, 3))
        self.assertEqual(meta["zero_ids"], ["b"])
        self.assertEqual(meta["zero_by_intent"], {"b": 1})
        self.assertEqual(meta["geometry_ids"], meta["common_ids"])
        self.assertEqual(meta["geometry_ids"], ["c"])
        with self.assertRaises(ValueError):
            stratified_ids(test, set(), 1, 2025)

    def test_wrong_snapshot_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "domains.json"
            path.write_text("local data")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_clinc(Path(tmp), self.cfg["dataset"], download=True)
            self.assertEqual(path.read_text(), "local data")


class EvaluationTests(unittest.TestCase):
    def test_label_silhouettes_match_both_true_partitions(self):
        x = np.array([[0., 0.], [0., 1.], [3., 2.], [3., 1.], [9., 9.], [10., 9.]])
        intents, domains = list("aabbcc"), list("111122")
        for matrix in (x, csr_matrix(x)):
            scores = label_silhouettes(matrix, intents, domains)
            self.assertAlmostEqual(scores["intent"], silhouette_score(x, intents))
            self.assertAlmostEqual(scores["domain"], silhouette_score(x, domains))
        self.assertEqual(label_silhouettes(x, list("abcdef"), ["one"] * 6),
                         {"intent": None, "domain": None})
        with self.assertRaisesRegex(ValueError, "標籤"):
            label_silhouettes(x, intents[:-1], domains)

    def test_purity_excludes_self_and_orders_ties_by_hash(self):
        x = np.zeros((4, 2))
        ids = ["a", "b", "c", "d"]
        labels = ["red", "blue", "blue", "red"]
        rank = sorted(range(4), key=lambda i: hashlib.sha256(f"42|{ids[i]}".encode()).digest())
        expected = sum(labels[i] == labels[next(j for j in rank if j != i)] for i in rank) / 4
        for keys, values in ((ids, labels), (ids[::-1], labels[::-1])):
            scores = neighborhood_purity(x, keys, values, [1, 3])
            self.assertEqual(scores["purity@1"], expected)
            self.assertAlmostEqual(scores["purity@3"], 1 / 3)
        with self.assertRaises(ValueError):
            neighborhood_purity(x, ids, labels, [4])

    def test_projection_is_independent_of_other_test_rows(self):
        train = np.arange(24, dtype=float).reshape(6, 4)
        for method in ("svd", "rp"):
            together = project(train, train[:3], method, 2, 11)
            alone = project(train, train[:1], method, 2, 11)
            self.assertEqual(together.shape, (3, 2))
            np.testing.assert_allclose(together[:1], alone, atol=1e-10)

    def test_domain_alignment_uses_present_domains(self):
        x = np.array([[0.0], [0.1], [10.0], [10.1], [20.0], [20.1]])
        scores = domain_alignment(x, list("abcdef"), list("112233"))
        self.assertAlmostEqual(scores["domain_nmi"], 1)
        self.assertAlmostEqual(scores["domain_ari"], 1)


class CommandTests(unittest.TestCase):
    def test_demo_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:

            def run(step, check=True):
                script = next((ROOT / "scripts").glob(f"{step:02}_*.py"))
                return subprocess.run(
                    [sys.executable, str(script), "--demo", "--work-dir", tmp],
                    cwd=tmp,
                    check=check,
                    capture_output=True,
                    text=True,
                )

            for step in range(1, 5):
                run(step)
            output = Path(tmp) / "outputs/demo/A/svd-11"
            report = json.loads((output / "reduction.json").read_text())
            downstream = json.loads((output / "downstream.json").read_text())
            self.assertEqual(report["key"], downstream["key"])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(set(downstream["scores"]), {"original", "16", "32"})
            self.assertEqual(np.load(output / "d2.npy").shape, (120, 2))
            self.assertTrue((output / "structure.png").read_bytes().startswith(b"\x89PNG"))
            self.assertFalse((Path(tmp) / "data/clinc150").exists())
            path = output / "d32.npy"
            self.assertEqual(report["projection_sha256"]["32"], hashlib.sha256(path.read_bytes()).hexdigest())
            np.save(path, np.ones_like(np.load(path)))
            self.assertIn("SHA-256", run(3, check=False).stderr)
            report.pop("projection_sha256")
            (output / "reduction.json").write_text(json.dumps(report))
            self.assertIn("缺少 SHA-256", run(3, check=False).stderr)
            report["key"] = "stale"
            (output / "reduction.json").write_text(json.dumps(report))
            rejected = run(3, check=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("02_run_reduction.py", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
