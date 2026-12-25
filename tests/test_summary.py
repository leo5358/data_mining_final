"""RQ2 threshold, data consistency and offline CLI regression checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from math import sqrt
from pathlib import Path
from statistics import mean

import yaml

from src.distances import TFIDF_DISTANCE
from src.summary import summarize, summarize_held_out, summarize_held_out_geometry

ROOT = Path(__file__).resolve().parents[1]


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"seeds": [11, 23], "dimensions": [32, 8, 16], "neighbors": [5, 15]}
        self.manifest = {
            "key": "sample-set",
            "revision": "revision",
            "split": "A",
            "common_ids": list(range(20)),
            "coverage": 1.0,
            "tfidf": {},
        }

        def scores(purity):
            return {"purity@5": 0.9, "purity@15": purity, "domain_nmi": 0.6, "domain_ari": -0.1}

        self.reports = {}
        for method in ("svd", "rp"):
            for seed, purity in [(11, 0.75), (23, 0.77)]:
                self.reports[f"{method}-{seed}"] = {
                    "method": method,
                    "tfidf_distance": TFIDF_DISTANCE,
                    "seed": seed,
                    "n": 20,
                    "sklearn": "1.10.0",
                    "status": "complete",
                    "key": "sample-set",
                    "revision": "revision",
                    "dimensions": [32, 8, 16],
                    "neighbors": [5, 15],
                    "split": "A",
                    "scores": {
                        "original": scores(0.8),
                        "8": scores(purity),
                        "16": scores(0.6),
                        "32": scores(0.9),
                    },
                }

    def summarize(self):
        return summarize(self.reports, self.manifest, self.cfg)["methods"]["svd"]

    def test_minimum_inclusive_threshold_on_nonmonotone_curve(self):
        result = self.summarize()
        self.assertEqual(result["d95"], 8)
        self.assertEqual(result["status"], "reached")
        point = result["by_dimension"]["8"]
        self.assertAlmostEqual(point["purity@15"]["sd"], sqrt(2) * 0.01)
        self.assertAlmostEqual(point["retention"]["mean"], 0.95)
        self.assertAlmostEqual(point["retention"]["sd"], sqrt(2) * 0.01 / 0.8)
        self.assertGreater(result["by_dimension"]["32"]["retention"]["mean"], 1)

    def test_not_reached_and_zero_are_distinct(self):
        for report in self.reports.values():
            report["scores"]["original"]["purity@15"] = 1
        result = self.summarize()
        self.assertIsNone(result["d95"])
        self.assertEqual(result["status"], "not_reached")
        for report in self.reports.values():
            report["scores"]["original"]["purity@15"] = 0
        result = self.summarize()
        self.assertEqual(result["status"], "undefined")
        self.assertIsNone(result["d95"])
        self.assertIsNone(result["by_dimension"]["8"]["retention"])

    def test_single_seed_and_domain_delta(self):
        self.cfg["seeds"] = [11]
        self.reports["svd-11"]["scores"]["8"]["domain_nmi"] = 0.1
        point = self.summarize()["by_dimension"]["8"]
        self.assertAlmostEqual(point["domain_nmi"]["delta"], -0.5)
        self.assertIsNone(point["domain_nmi"]["sd"])
        self.assertIsNone(point["retention"]["sd"])

    def test_reject_incomplete_or_incompatible_runs(self):
        report = self.reports["rp-23"]
        for field, value in [
            ("key", "stale"),
            ("tfidf_distance", "old"),
            ("split", "B2"),
            ("seed", 42),
            ("method", "svd"),
            ("status", "failed"),
            ("dimensions", [8]),
            ("sklearn", "other"),
        ]:
            with self.subTest(field=field):
                self.reports["rp-23"] = {**report, field: value}
                with self.assertRaisesRegex(ValueError, f"rp-23.*{field}"):
                    self.summarize()
        del self.reports["rp-23"]
        with self.assertRaisesRegex(ValueError, "rp-23"):
            self.summarize()

    def test_reject_invalid_scores_and_different_baselines(self):
        scores = self.reports["svd-23"]["scores"]
        scores["original"]["purity@15"] = 0.65
        with self.assertRaisesRegex(ValueError, "原始基準"):
            self.summarize()
        scores["original"]["purity@15"] = 0.8
        scores["8"]["purity@15"] = float("nan")
        with self.assertRaisesRegex(ValueError, "8.*purity@15"):
            self.summarize()
        del scores["8"]
        with self.assertRaisesRegex(ValueError, "8.*purity@5"):
            self.summarize()

    def test_reject_duplicate_seeds(self):
        self.cfg["seeds"] = [11, 11]
        with self.assertRaisesRegex(ValueError, "seeds"):
            self.summarize()

    def test_geometry_uses_split_means_and_keeps_undefined_values(self):
        def split(name, n, score):
            row = {"continuity": {"mean": score, "sd": 0.1},
                   "spearman": None if name == "B1" else {"mean": 0.5, "sd": 0.1}}
            return {
                **self.manifest, **self.cfg, "representation": "tfidf", "split": name,
                "tfidf_distance": TFIDF_DISTANCE,
                "geometry_n": n, "dimensions": [8], "sklearn": "test", "k": 15,
                "status": "complete", "original": {"continuity": 1, "spearman": 1},
                "methods": {"svd": {"by_dimension": {"8": row}}},
            }

        groups = {"B1": ["alpha"], "B2": ["beta"]}
        splits = {"B1": split("B1", 45, 0.5), "B2": split("B2", 90, 1)}
        report = summarize_held_out_geometry(splits, groups)
        self.assertEqual(report["tfidf_distance"], TFIDF_DISTANCE)
        means = report["equal_weight_mean"]
        self.assertEqual(means["original"]["spearman"], 1)
        self.assertEqual(means["by_method"]["svd"]["8"], {"continuity": 0.75, "spearman": None})
        with self.assertRaisesRegex(ValueError, "所有留出組"):
            summarize_held_out_geometry({"B1": splits["B1"]}, groups)
        for key, value in (("k", 5), ("seeds", [42]), ("sklearn", "other"), ("split", "B1"),
                           ("status", "failed")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "B2"):
                summarize_held_out_geometry({**splits, "B2": {**splits["B2"], key: value}}, groups)

    def test_held_out_average_weights_splits_equally_and_preserves_undefined_values(self):
        groups = {"B1": ["one"], "B2": ["two"]}
        summaries = {}
        manifests = {}
        for split, n, baseline in [("B1", 20, 0.8), ("B2", 30, 0.4)]:
            manifests[split] = {**self.manifest, "split": split, "common_ids": list(range(n))}
            for run in self.reports.values():
                run.update(split=split, n=n)
                run["scores"]["original"]["purity@15"] = baseline
            summaries[split] = summarize(self.reports, manifests[split], self.cfg)
        report = summarize_held_out(summaries, groups)
        self.assertEqual(report["tfidf_distance"], TFIDF_DISTANCE)
        for split in groups:
            old = summaries[split].copy()
            old.pop("tfidf_distance")
            with self.assertRaisesRegex(ValueError, "tfidf_distance"):
                summarize_held_out({**summaries, split: old}, groups)
        point = report["equal_weight_mean"]["by_method"]["svd"]["8"]
        self.assertAlmostEqual(point["retention"], mean([0.76 / 0.8, 0.76 / 0.4]))

        for run in self.reports.values():
            run["scores"]["original"]["purity@15"] = 0
        summaries["B2"] = summarize(self.reports, manifests["B2"], self.cfg)
        report = summarize_held_out(summaries, groups)
        point = report["equal_weight_mean"]["by_method"]["svd"]["8"]
        self.assertIsNone(point["retention"])
        self.assertEqual(point["domain_nmi_delta"], 0)


class SummaryCommandTests(unittest.TestCase):
    def test_run_missing_then_reuse_existing_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
            cfg["seeds"] = [42]
            # Each synthetic B split needs more than 2*15 samples for geometry.
            cfg["demo"]["geometry_per_intent"] = 6
            config = root / "custom.yaml"
            config.write_text(yaml.safe_dump(cfg))

            def run(script, *flags, check=True):
                return subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / script),
                        "--config",
                        str(config),
                        "--demo",
                        "--work-dir",
                        tmp,
                        *flags,
                    ],
                    check=check,
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                )

            run("01_prepare_data.py")
            step = "05_summarize.py"
            out = root / "outputs/demo/B2"
            missing = run(step, "--split", "B2", check=False)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("--run-missing", missing.stderr)
            self.assertFalse((out / "summary.json").exists())

            run(step, "--split", "B2", "--run-missing")
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["seeds"], [42])
            self.assertEqual(report["split"], "B2")
            self.assertEqual(set(report["methods"]), {"svd", "rp"})
            self.assertTrue((out / "retention.png").read_bytes().startswith(b"\x89PNG"))
            path = out / "rp-42/reduction.json"
            old_time = path.stat().st_mtime_ns
            run(step, "--split", "B2", "--run-missing")
            self.assertEqual(old_time, path.stat().st_mtime_ns)

            run(step, "--cross-domain", "--run-missing")
            self.assertEqual(old_time, path.stat().st_mtime_ns)
            cross = root / "outputs/demo/cross-domain"
            grouped = json.loads((cross / "summary.json").read_text())
            self.assertEqual(set(grouped["splits"]), {"B1", "B2", "B3", "B4"})
            self.assertEqual(grouped["splits"]["B2"], report)
            self.assertTrue((cross / "retention.png").read_bytes().startswith(b"\x89PNG"))

            run("07_geometry.py", "--cross-domain")
            geometry = json.loads((cross / "geometry.json").read_text())
            self.assertTrue((cross / "geometry.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(geometry["held_out_domains"], cfg["splits"]["held_out"])
            self.assertEqual(geometry["splits"]["B2"]["geometry_n"], 36)
            single = json.loads((out / "geometry/rp.json").read_text())
            self.assertEqual(set(single["projection_sha256"]), {"rp-42"})
            self.assertEqual(set(geometry["splits"]["B2"]["projection_sha256"]), {"svd-42", "rp-42"})
            self.assertEqual(geometry["splits"]["B2"]["methods"]["rp"]["scores"], single["scores"])
            self.assertEqual(set(geometry["equal_weight_mean"]["by_method"]), {"svd", "rp"})

            run("08_plot_projections.py", "--split", "B2")
            self.assertTrue((out / "projections.png").read_bytes().startswith(b"\x89PNG"))
            run("09_label_silhouette.py", "--split", "B2")
            labels = json.loads((out / "label_silhouette.json").read_text())
            self.assertEqual(labels["n"], 108)
            self.assertEqual(labels["key"], single["key"])
            self.assertEqual(set(labels["original"]), {"intent", "domain"})
            self.assertIsNone(labels["methods"]["rp"]["by_dimension"]["2"]["intent"]["sd"])
            for flags in [("--cross-domain", "--split", "A"), ("--cross-domain", "--method", "svd"),
                          ("--include-umap",)]:
                self.assertNotEqual(run("07_geometry.py", *flags, check=False).returncode, 0)

            other = out / "svd-42/d2.npy"
            (out / "rp-42/d2.npy").write_bytes(other.read_bytes())
            for script in ("08_plot_projections.py", "09_label_silhouette.py"):
                self.assertIn("SHA-256", run(script, "--split", "B2", check=False).stderr)

            path.write_text('{"status": "failed"}')
            rejected = run(step, "--split", "B2", "--run-missing", check=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("rp-42", rejected.stderr)
            rejected = run("08_plot_projections.py", "--split", "B2", check=False)
            self.assertIn("rp-42", rejected.stderr)
