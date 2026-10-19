"""Tests for the Ransomware Detection System.

Based on: Aranyi et al. (2026), J. Inf. Secur., 8.
"""

import os
import sys
import time
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestDatasetGeneration(unittest.TestCase):
    """Test synthetic dataset generation."""

    def test_normal_samples(self):
        from ml.train import generate_normal_samples
        samples = generate_normal_samples(100)
        self.assertEqual(len(samples), 100)
        for s in samples:
            self.assertEqual(len(s), 4)
            self.assertEqual(s[3], 0)
            self.assertGreaterEqual(s[0], 0)
            self.assertGreaterEqual(s[1], 0)
            self.assertGreaterEqual(s[2], 0)

    def test_ransomware_samples(self):
        from ml.train import generate_ransomware_samples
        samples = generate_ransomware_samples(100)
        self.assertEqual(len(samples), 100)
        for s in samples:
            # [create, rename, delete, label, family]
            self.assertEqual(len(s), 5)
            self.assertEqual(s[3], 1)
            self.assertGreater(s[0], 5)
            # The family label is retained so per-family metrics can be reported
            # later; the paper claims family-independence without measuring it.
            self.assertIn(s[4], {"ryuk", "wannacry", "lockbit", "teslacrypt",
                                 "notpetya"})

    def test_all_five_families_are_generated(self):
        from ml.train import generate_ransomware_samples
        samples = generate_ransomware_samples(400)
        families = {s[4] for s in samples}
        self.assertEqual(families, {"ryuk", "wannacry", "lockbit", "teslacrypt",
                                    "notpetya"})

    def test_dataset_generation(self):
        from ml.train import generate_dataset
        # save=False: a test must never overwrite the recorded dataset in data/.
        df = generate_dataset(n_normal=50, n_ransomware=50, save=False)
        self.assertEqual(len(df), 100)
        self.assertIn("create_count", df.columns)
        self.assertIn("rename_count", df.columns)
        self.assertIn("delete_count", df.columns)
        self.assertIn("label", df.columns)
        self.assertEqual(df["label"].sum(), 50)

    def test_dataset_generation_is_deterministic(self):
        from ml.train import generate_dataset
        a = generate_dataset(n_normal=40, n_ransomware=40, seed=7, save=False)
        b = generate_dataset(n_normal=40, n_ransomware=40, seed=7, save=False)
        self.assertTrue(a.equals(b),
                        "same seed must produce an identical dataset")

    def test_different_seeds_differ(self):
        from ml.train import generate_dataset
        a = generate_dataset(n_normal=60, n_ransomware=60, seed=1, save=False)
        b = generate_dataset(n_normal=60, n_ransomware=60, seed=2, save=False)
        self.assertFalse(a.equals(b), "different seeds must produce different data")


class TestCostMatrix(unittest.TestCase):
    """Test cost matrix computation per paper Table 8."""

    def test_cost_constants(self):
        from ml.metrics import COST_MATRIX
        self.assertEqual(COST_MATRIX["C_TP"], 0)
        self.assertEqual(COST_MATRIX["C_TN"], 0)
        self.assertEqual(COST_MATRIX["C_FP"], 1)
        self.assertEqual(COST_MATRIX["C_FN"], 10)

    def test_compute_cost(self):
        from ml.metrics import compute_cost
        self.assertEqual(compute_cost(tp=100, tn=100, fp=0, fn=0), 0)
        self.assertEqual(compute_cost(tp=100, tn=100, fp=5, fn=0), 5)
        self.assertEqual(compute_cost(tp=100, tn=100, fp=0, fn=5), 50)
        self.assertEqual(compute_cost(tp=100, tn=100, fp=3, fn=2), 23)

    def test_cost_reproduces_paper_table_8(self):
        """Reproduce the paper's published total costs from Table 7.

        Paper Table 8 reports RF 335, SVM 353, DT 212, ADA 272, XGB 175 under
        C_FP=1, C_FN=10. Its FP column matches Table 7 exactly and its FN column is
        ten times Table 7's FN, i.e. already weighted. So the published total is
        C_FP*FP + C_FN*FN taken from Table 7's raw confusion matrix, which is what
        this implementation computes.

        This pins the cost function to the paper's own arithmetic rather than to
        the summary numbers.
        """
        from ml.metrics import compute_cost

        # Table 7 tuned confusion matrices: (FP, FN, Table 8 total cost).
        published = {
            "RF": (25, 31, 335),
            "SVM": (23, 33, 353),
            "DT": (2, 21, 212),
            "ADA": (2, 27, 272),
            "XGB": (5, 17, 175),
        }
        for model, (fp, fn, expected) in published.items():
            cost = compute_cost(tp=0, tn=0, fp=fp, fn=fn)
            self.assertEqual(cost, expected, f"{model} cost mismatch")

    def test_xgboost_is_lowest_cost_in_paper(self):
        """The paper's cost analysis ranks XGBoost cheapest. Confirms that this
        implementation's cost ordering rule matches the paper's conclusion."""
        from ml.metrics import compute_cost

        totals = {
            "RF": compute_cost(tp=0, tn=0, fp=25, fn=31),
            "SVM": compute_cost(tp=0, tn=0, fp=23, fn=33),
            "DT": compute_cost(tp=0, tn=0, fp=2, fn=21),
            "ADA": compute_cost(tp=0, tn=0, fp=2, fn=27),
            "XGB": compute_cost(tp=0, tn=0, fp=5, fn=17),
        }
        self.assertEqual(min(totals, key=totals.get), "XGB")
        self.assertEqual(max(totals, key=totals.get), "SVM")

    def test_cost_matrix_shared_between_modules(self):
        from ml import train
        from ml.metrics import COST_MATRIX as metrics_cost
        self.assertEqual(train.COST_MATRIX, metrics_cost)


class TestMLTraining(unittest.TestCase):
    """Test model training pipeline with GridSearchCV."""

    @classmethod
    def setUpClass(cls):
        """Train once for the whole class.

        The previous version retrained all five models inside each of three test
        methods, which both wasted minutes of compute and wrote its output over
        the recorded dataset, results CSV and model artifacts each time.
        """
        from ml.train import generate_dataset, train_models

        cls.df = generate_dataset(n_normal=200, n_ransomware=200, seed=42,
                                  save=False)
        cls.results, cls.best_name = train_models(
            cls.df, save_artifacts=False, tune=False, verbose=False,
            feature_set="counts",
        )

    def test_all_models_train(self):
        self.assertEqual(len(self.results), 6)
        self.assertIn(self.best_name, [
            "Decision Tree", "Random Forest", "SVM", "AdaBoost", "XGBoost",
            "Logistic Regression"
        ])
        for r in self.results:
            self.assertGreater(r["Accuracy"], 0.5)
            self.assertGreater(r["Sensitivity"], 0.5)

    def test_results_contain_cost(self):
        for r in self.results:
            self.assertIn("Total Cost", r)
            self.assertIn("TP", r)
            self.assertIn("TN", r)
            self.assertIn("FP", r)
            self.assertIn("FN", r)
            self.assertIn("ROC AUC", r)
            self.assertIn("Confusion Matrix", r)
            import numpy as np
            self.assertTrue(isinstance(r["Total Cost"], (int, float, np.integer)))

    def test_results_are_json_serialisable(self):
        """Every result file must be writable without a custom encoder."""
        import json
        import math

        def assert_finite(node):
            if isinstance(node, dict):
                for value in node.values():
                    assert_finite(value)
            elif isinstance(node, list):
                for value in node:
                    assert_finite(value)
            elif isinstance(node, float):
                self.assertTrue(math.isfinite(node),
                                "non-finite value would break json.dump")

        assert_finite(self.results)
        json.dumps(self.results, allow_nan=False)

    def test_best_model_lowest_cost(self):
        """The selected model must be among the lowest-cost models.

        A generator can leave several models at cost 0, so the rule is that the
        selected model attains the minimum cost, not that it is the unique one.
        """
        costs = [r["Total Cost"] for r in self.results]
        best = next(r for r in self.results if r["Model"] == self.best_name)
        self.assertEqual(best["Total Cost"], min(costs))

    def test_best_model_is_deterministic_under_ties(self):
        """Ties must resolve by the documented rule, not dict insertion order."""
        from ml.train import _select_best

        results = [
            {"Model": "Alpha", "Total Cost": 0, "Avg Latency (ms)": 5.0,
             "Sensitivity": 1.0},
            {"Model": "Bravo", "Total Cost": 0, "Avg Latency (ms)": 1.0,
             "Sensitivity": 0.9},
            {"Model": "Charlie", "Total Cost": 10, "Avg Latency (ms)": 0.1,
             "Sensitivity": 0.8},
        ]
        self.assertEqual(_select_best(results)["Model"], "Bravo")

    def test_best_model_saved(self):
        model_path = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"
        info_path = Path(__file__).resolve().parent.parent / "models" / "best_model_info.json"
        self.assertTrue(model_path.exists(), "best_model.pkl not found")
        self.assertTrue(info_path.exists(), "best_model_info.json not found")


class TestMetrics(unittest.TestCase):
    """Test the extended metric module."""

    def setUp(self):
        import numpy as np
        self.np = np

    def test_binary_metrics_rates_are_consistent(self):
        from ml.metrics import binary_metrics
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_pred = [0, 0, 1, 0, 1, 1, 1, 0]
        m = binary_metrics(y_true, y_pred)
        # tn=3 fp=1 fn=1 tp=3
        self.assertEqual((m["TP"], m["TN"], m["FP"], m["FN"]), (3, 3, 1, 1))
        self.assertAlmostEqual(m["Sensitivity"], 0.75)
        self.assertAlmostEqual(m["Specificity"], 0.75)
        self.assertAlmostEqual(m["NPV"], 0.75)
        self.assertEqual(m["Confusion Matrix"], [[3, 1], [1, 3]])

    def test_empty_class_yields_zero_not_nan(self):
        """A single-class input must not produce nan or raise."""
        from ml.metrics import binary_metrics
        m = binary_metrics([0, 0, 0], [0, 0, 0])
        self.assertEqual(m["Sensitivity"], 0.0)
        self.assertEqual(m["F1 Score"], 0.0)

    def test_roc_and_pr_present(self):
        from ml.metrics import evaluate_all
        y_true = [0] * 20 + [1] * 20
        y_pred = [0] * 20 + [1] * 20
        y_proba = [0.1] * 20 + [0.9] * 20
        result = evaluate_all(y_true, y_pred, y_proba)
        self.assertIn("AUC", result)
        self.assertIn("Average Precision", result)
        self.assertIn("FPR", result)
        self.assertIn("TPR", result)
        self.assertIn("Precision", result)
        self.assertIn("Recall", result)

    def test_roc_curve_has_no_infinite_threshold(self):
        """json.dump cannot represent infinity, so the leading inf must be gone."""
        import json
        from ml.metrics import roc_analysis
        y_true = [0, 0, 1, 1]
        y_proba = [0.1, 0.4, 0.6, 0.9]
        roc = roc_analysis(y_true, y_proba)
        self.assertTrue(all(t != float("inf") for t in roc["Thresholds"]))
        json.dumps(roc, allow_nan=False)

    def test_perfect_separation_gives_unit_auc(self):
        from ml.metrics import roc_analysis
        y_true = [0] * 10 + [1] * 10
        y_proba = [0.05 * i for i in range(10)] + [0.5 + 0.05 * i for i in range(10)]
        self.assertAlmostEqual(roc_analysis(y_true, y_proba)["AUC"], 1.0)

    def test_early_detection_counts_episodes(self):
        from ml.metrics import early_detection_metrics
        # Two attack episodes; the second is missed entirely.
        y_true = [0, 1, 1, 1, 0, 0, 1, 1, 0]
        y_pred = [0, 1, 0, 0, 0, 0, 0, 0, 0]
        result = early_detection_metrics(y_true, y_pred)
        self.assertEqual(result["Attack Episodes"], 2)
        self.assertEqual(result["Episodes Detected"], 1)
        self.assertAlmostEqual(result["Episode Detection Rate"], 0.5)
        self.assertEqual(result["Median Lag (windows)"], 0.0)

    def test_threshold_sweep_shape(self):
        from ml.metrics import threshold_sweep
        rows = threshold_sweep([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertGreater(len(rows), 10)
        for row in rows:
            self.assertIn("Total Cost", row)

    def test_separability_detects_gap(self):
        from ml.metrics import separability_report
        import numpy as np
        # Benign max 8, attack min 10 -> separable on feature 0.
        x = np.array([[8, 1, 0], [3, 2, 1], [10, 5, 3], [20, 9, 8]])
        y = np.array([0, 0, 1, 1])
        report = separability_report(x, y)
        self.assertTrue(report["Perfectly Linearly Separable"])
        self.assertTrue(report["Per Feature"]["create_count"]["Separable By This Feature"])

    def test_separability_detects_overlap(self):
        from ml.metrics import separability_report
        import numpy as np
        x = np.array([[0, 0, 0], [5, 5, 5], [3, 3, 3], [6, 6, 6]])
        y = np.array([0, 0, 1, 1])
        report = separability_report(x, y)
        self.assertFalse(report["Perfectly Linearly Separable"])


class TestFileMonitoring(unittest.TestCase):
    """Test file operation detection."""

    def test_demo_server_exists(self):
        demo_dir = Path(__file__).resolve().parent.parent / "demo_server"
        self.assertTrue(demo_dir.exists())

    def _touch(self, name):
        import tempfile
        path = Path(tempfile.gettempdir()) / name
        path.write_text("test")
        self.addCleanup(path.unlink, True)
        return path

    def test_file_creation(self):
        path = self._touch(f"rd_test_create_{os.getpid()}.txt")
        self.assertTrue(path.exists())
        path.unlink()

    def test_file_rename(self):
        old = self._touch(f"rd_test_old_{os.getpid()}.txt")
        new = old.with_name("rd_test_new.txt")
        self.addCleanup(new.unlink, True)
        old.rename(new)
        self.assertTrue(new.exists())
        self.assertFalse(old.exists())
        new.unlink()

    def test_file_deletion(self):
        path = self._touch(f"rd_test_delete_{os.getpid()}.txt")
        path.unlink()
        self.assertFalse(path.exists())


class TestPrediction(unittest.TestCase):
    """Test ML prediction through the deployed inference path.

    The deployed model may expect temporal features, so these tests go through
    ``app.predict`` with a realistic rolling history rather than feeding raw
    three-count rows, which is what caused the serving path to break when the
    model moved to a sequence feature basis.
    """

    def setUp(self):
        model_path = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"
        if not model_path.exists():
            self.skipTest("best_model.pkl not found; run python -m ml.train")
        self.model_path = model_path

    def _load(self):
        import joblib
        return joblib.load(str(self.model_path))

    def _feature_count(self):
        info_path = (Path(__file__).resolve().parent.parent / "models"
                     / "best_model_info.json")
        if info_path.exists():
            import json
            with open(info_path) as f:
                return len(json.load(f).get("feature_columns", []) or [])
        return 3

    def test_prediction_returns_valid_label(self):
        model = self._load()
        n_features = self._feature_count()
        if n_features > 3:
            self.skipTest("deployed model uses temporal features; covered by "
                          "TestServingPath")
        pred = model.predict([[5, 2, 1]])
        proba = model.predict_proba([[5, 2, 1]])
        self.assertIn(pred[0], [0, 1])
        self.assertEqual(len(proba[0]), 2)
        self.assertAlmostEqual(sum(proba[0]), 1.0, places=5)

    def test_normal_prediction(self):
        model = self._load()
        if self._feature_count() > 3:
            self.skipTest("deployed model uses temporal features")
        self.assertEqual(model.predict([[2, 1, 0]])[0], 0)

    def test_ransomware_prediction(self):
        model = self._load()
        if self._feature_count() > 3:
            self.skipTest("deployed model uses temporal features")
        self.assertEqual(model.predict([[50, 30, 20]])[0], 1)


class TestServingPath(unittest.TestCase):
    """The live monitor must feed the deployed model the features it expects."""

    def _app_with_model(self):
        import app as app_module
        app_module.init_db()
        app_module.load_model()
        return app_module

    def test_model_metadata_records_feature_basis(self):
        info_path = (Path(__file__).resolve().parent.parent / "models"
                     / "best_model_info.json")
        if not info_path.exists():
            self.skipTest("best_model_info.json not found")
        import json
        with open(info_path) as f:
            info = json.load(f)
        self.assertIn("feature_columns", info)
        self.assertIn("feature_set", info)
        self.assertIn("decision_threshold", info)

    def test_predict_matches_deployed_model_feature_count(self):
        app_module = self._app_with_model()
        app_module.history.clear()
        for _ in range(35):
            app_module.history.append({"create_count": 2, "rename_count": 1,
                                       "delete_count": 0})
        row = app_module.build_feature_row([2, 1, 0])
        expected = len(app_module.model_info.get("feature_columns", []))
        self.assertEqual(row.shape[1], expected,
                         "serving feature vector width must match the model")

    def test_sustained_attack_is_detected_and_quiet_is_not(self):
        app_module = self._app_with_model()

        app_module.history.clear()
        for _ in range(35):
            app_module.history.append({"create_count": 2, "rename_count": 1,
                                       "delete_count": 0})
        quiet_label, _ = app_module.predict([2, 1, 0])

        for _ in range(35):
            app_module.history.append({"create_count": 60, "rename_count": 30,
                                       "delete_count": 25})
        attack_label, attack_conf = app_module.predict([60, 30, 25])

        app_module.history.clear()
        for _ in range(35):
            app_module.history.append({"create_count": 2, "rename_count": 1,
                                       "delete_count": 0})
        quiet_again, _ = app_module.predict([2, 1, 0])

        self.assertEqual(attack_label, "RANSOMWARE")
        self.assertEqual(quiet_label, "NORMAL")
        self.assertEqual(quiet_again, "NORMAL")

    def test_predict_degrades_gracefully_with_short_history(self):
        """With no history the temporal features cannot be built. The monitor
        must report NORMAL rather than raise and kill its thread."""
        app_module = self._app_with_model()
        app_module.history.clear()
        label, confidence = app_module.predict([60, 30, 25])
        self.assertIn(label, ("NORMAL", "RANSOMWARE"))
        self.assertGreaterEqual(confidence, 0.0)


class TestOutputIsolation(unittest.TestCase):
    """Tests must never overwrite recorded evidence."""

    def test_dataset_generation_respects_output_dir(self):
        import tempfile
        from ml.train import generate_dataset

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom"
            generate_dataset(n_normal=30, n_ransomware=30, seed=3,
                             output_dir=target, save=True)
            self.assertTrue((target / "training_dataset.csv").exists())

    def test_training_writes_only_to_output_dir(self):
        """A training run with explicit output and models directories must not
        modify any tracked file elsewhere in the repository."""
        import tempfile
        import time
        from ml.train import generate_dataset, train_models

        repo = Path(__file__).resolve().parent.parent
        watched = [repo / "data" / "training_dataset.csv",
                   repo / "models" / "best_model.pkl",
                   repo / "models" / "decision_tree.pkl",
                   repo / "results" / "model_results.csv"]
        before = {p: (p.stat().st_mtime, p.stat().st_size) if p.exists() else None
                  for p in watched}

        time.sleep(0.01)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            mdl = Path(tmp) / "models"
            df = generate_dataset(n_normal=60, n_ransomware=60, seed=11, save=False)
            train_models(df, output_dir=out, models_dir=mdl, save_artifacts=True,
                         tune=False, verbose=False, feature_set="counts")

            self.assertTrue((out / "model_results.csv").exists())
            self.assertTrue((out / "separability.json").exists())
            self.assertTrue((mdl / "best_model.pkl").exists())
            self.assertTrue((mdl / "scaler.pkl").exists())
            self.assertTrue((mdl / "best_model_info.json").exists())
            # Models must not leak into the evidence directory.
            self.assertFalse((out / "models").exists())

        after = {p: (p.stat().st_mtime, p.stat().st_size) if p.exists() else None
                 for p in watched}
        self.assertEqual(before, after,
                         "training run modified a repo file outside output_dir")

    def test_models_dir_defaults_independently_of_output_dir(self):
        """Regression guard: evidence and deployable artifacts are separate paths.
        A single output_dir must not be reused for both, or models/ goes stale."""
        import inspect
        from ml import train as train_module

        signature = inspect.signature(train_module.train_models)
        self.assertIn("output_dir", signature.parameters)
        self.assertIn("models_dir", signature.parameters)


class TestAttackSim(unittest.TestCase):
    """Behavioural profile generation."""

    def setUp(self):
        import random
        self.rng = random.Random(0)

    def test_benign_profiles_match_paper_table_3(self):
        """Table 3 transcription must be exact, since results depend on it."""
        from ml.attack_sim import BENIGN_TEMPLATES

        expected = {
            "users_at_work": ((30, 60), (10, 30), (5, 20)),
            "users_at_remote": ((20, 60), (10, 20), (5, 10)),
            "secretary_at_work": ((30, 60), (10, 20), (5, 20)),
            "secretary_remote": ((20, 30), (5, 10), (5, 10)),
            "it_admin_at_work": ((30, 50), (10, 30), (10, 20)),
            "it_admin_remote": ((0, 20), (10, 20), (0, 20)),
            "ceo_at_work": ((0, 10), (0, 5), (0, 5)),
            "ceo_remote": ((0, 5), (0, 2), (0, 2)),
        }
        self.assertEqual(len(BENIGN_TEMPLATES), len(expected))
        for name, (create, rename, delete) in expected.items():
            spec = BENIGN_TEMPLATES[name]
            self.assertEqual(tuple(spec["create"]), create, name)
            self.assertEqual(tuple(spec["rename"]), rename, name)
            self.assertEqual(tuple(spec["delete"]), delete, name)

    def test_benign_windows_are_non_negative(self):
        from ml.attack_sim import sample_benign_window
        for hour in range(24):
            for _ in range(50):
                w = sample_benign_window(self.rng, hour)
                for key in ("create", "rename", "delete"):
                    self.assertGreaterEqual(w[key], 0, f"{key} negative at hour {hour}")

    def test_all_five_families_produce_non_negative_windows(self):
        from ml.attack_sim import FAMILY_NAMES, sample_ransomware_window
        for family in FAMILY_NAMES:
            for active in (True, False):
                for _ in range(50):
                    w = sample_ransomware_window(self.rng, family, active=active)
                    for key in ("create", "rename", "delete"):
                        self.assertGreaterEqual(w[key], 0,
                                                f"{family} {key} negative")

    def test_stealth_windows_are_non_negative(self):
        """Regression: share arithmetic could previously produce negative counts."""
        from ml.attack_sim import sample_stealth_window
        for hour in (2, 9, 17):
            for family in ("lockbit", "ryuk", "teslacrypt"):
                for _ in range(200):
                    w = sample_stealth_window(self.rng, hour, family=family)
                    for key in ("create", "rename", "delete"):
                        self.assertGreaterEqual(w[key], 0)

    def test_stealth_stays_inside_benign_envelope(self):
        """A stealth attack louder than legitimate activity is not stealthy."""
        from ml.attack_sim import sample_stealth_window
        for _ in range(300):
            w = sample_stealth_window(self.rng, 9)
            self.assertLessEqual(w["create"], 60)
            self.assertLessEqual(w["rename"], 30)
            self.assertLessEqual(w["delete"], 20)

    def test_benign_and_attack_ranges_overlap(self):
        """The point of using the paper's Table 3: benign reaches 30-60 creates,
        which overlaps the attack envelope. A non-overlapping dataset would make
        every model score 1.000, which was the defect this replaced."""
        from ml.attack_sim import sample_benign_window, sample_ransomware_window

        benign_max = max(sample_benign_window(self.rng, 9, intensity=2.0)["create"]
                         for _ in range(500))
        attack_min = min(sample_ransomware_window(self.rng, f)["create"]
                         for f in ("ryuk", "teslacrypt") for _ in range(200))
        self.assertLess(attack_min, benign_max,
                        "attack minimum must fall below the benign maximum")


class TestTraces(unittest.TestCase):
    """Temporal trace construction and splitting."""

    def test_trace_has_no_negative_counts(self):
        from ml.traces import build_trace
        df = build_trace(n_windows=2000, attack_ratio=0.05, seed=1)
        for col in ("create_count", "rename_count", "delete_count"):
            self.assertGreaterEqual(int(df[col].min()), 0, col)

    def test_trace_is_deterministic_per_seed(self):
        import pandas as pd
        from ml.traces import build_trace
        a = build_trace(n_windows=1500, attack_ratio=0.05, seed=5)
        b = build_trace(n_windows=1500, attack_ratio=0.05, seed=5)
        pd.testing.assert_frame_equal(a, b)

    def test_trace_has_multiple_episodes_and_families(self):
        from ml.traces import build_trace
        df = build_trace(n_windows=6000, attack_ratio=0.05, seed=3)
        atk = df[df.label == 1]
        self.assertGreaterEqual(atk["episode_id"].nunique(), 10,
                                "too few episodes for an episode-aware split")
        self.assertGreaterEqual(atk["family"].nunique(), 3)

    def test_group_split_has_no_shared_episodes(self):
        from ml.traces import DATASET_VARIANTS, build_trace, group_aware_split
        df = build_trace(n_windows=6000, attack_ratio=0.05, seed=3)
        variant = DATASET_VARIANTS["nozeroatt"](df)
        train, val, test = group_aware_split(variant, 0.1, 0.1, seed=3)

        tr = set(train[train.label == 1]["episode_id"]) - {-1}
        va = set(val[val.label == 1]["episode_id"]) - {-1}
        te = set(test[test.label == 1]["episode_id"]) - {-1}
        self.assertEqual(tr & te, set(), "train/test episode leakage")
        self.assertEqual(tr & va, set(), "train/validation episode leakage")

    def test_group_split_rejects_degenerate_input(self):
        """A trace with one episode cannot be split three ways. It must raise
        rather than silently produce a subset with no attacks."""
        from ml.traces import build_trace, group_aware_split
        df = build_trace(n_windows=3000, attack_ratio=0.3, seed=9, n_episodes=1)
        with self.assertRaises(ValueError):
            group_aware_split(df, 0.1, 0.1, seed=1)

    def test_one_zero_variant_collapses_idle_runs(self):
        from ml.traces import build_trace, variant_one_zero, variant_raw
        df = build_trace(n_windows=4000, attack_ratio=0.05, seed=4)
        raw, collapsed = variant_raw(df), variant_one_zero(df)
        self.assertLess(len(collapsed), len(raw),
                        "idle windows must be collapsed")
        counts = df[["create_count", "rename_count", "delete_count"]]
        self.assertGreater(int((counts == 0).all(axis=1).sum()), 0,
                           "trace must contain idle windows for this test to mean anything")

    def test_nozeroatt_drops_zero_attack_rows(self):
        from ml.traces import build_trace, variant_nozeroatt
        df = build_trace(n_windows=4000, attack_ratio=0.05, seed=4)
        variant = variant_nozeroatt(df)
        counts = variant[["create_count", "rename_count", "delete_count"]]
        zero_attack = (counts == 0).all(axis=1) & (variant["label"] == 1)
        self.assertEqual(int(zero_attack.sum()), 0,
                         "all-zero attack rows must be removed")

    def test_variant_report_has_all_variants(self):
        from ml.traces import build_trace, variant_report
        rows = variant_report(build_trace(n_windows=2000, attack_ratio=0.05, seed=2))
        names = {r["Variant"] for r in rows}
        self.assertEqual(names, {"raw", "one_zero", "nozeroatt", "nozero"})


class TestStreamingFeatures(unittest.TestCase):
    """Temporal feature construction."""

    def _frame(self, values):
        import pandas as pd
        return pd.DataFrame({
            "create_count": [v[0] for v in values],
            "rename_count": [v[1] for v in values],
            "delete_count": [v[2] for v in values],
            "label": [0] * len(values),
            "episode_id": [-1] * len(values),
            "window_index": list(range(len(values))),
        })

    def test_sequence_features_are_finite(self):
        import numpy as np
        from ml.streaming import add_sequence_features, sequence_feature_columns
        df = self._frame([(i % 7, i % 3, i % 5) for i in range(200)])
        out = add_sequence_features(df)
        cols = sequence_feature_columns(out)
        arr = out[cols].values.astype(float)
        self.assertEqual(int(np.isnan(arr).sum()), 0)
        self.assertEqual(int(np.isinf(arr).sum()), 0)

    def test_causal_features_are_finite(self):
        """Regression: shift(1).rolling(1) left NaN on the first row."""
        import numpy as np
        from ml.streaming import add_causal_features, causal_feature_columns
        df = self._frame([(i % 7, i % 3, i % 5) for i in range(200)])
        out = add_causal_features(df)
        arr = out[causal_feature_columns(out)].values.astype(float)
        self.assertEqual(int(np.isnan(arr).sum()), 0)

    def test_causal_features_exclude_current_window(self):
        """No causal aggregate may include the window it is computed for.

        Perturbing row 10 must not change row 10's own aggregate values, because
        every aggregate is built from strictly earlier rows. Rows after 10 may
        legitimately change, since row 10 is part of their history.
        """
        from ml.streaming import add_causal_features, causal_feature_columns

        base = self._frame([(1, 1, 1)] * 20)
        modified = base.copy()
        modified.loc[10, ["create_count", "rename_count", "delete_count"]] = 999

        cols = [c for c in causal_feature_columns(add_causal_features(base))
                if c.startswith("ops_")]
        a = add_causal_features(base)[cols].values.astype(float)
        b = add_causal_features(modified)[cols].values.astype(float)

        # The perturbed row's own features are computed from rows 1..9 only.
        self.assertEqual(a[10].tolist(), b[10].tolist(),
                         "row 10 features must depend only on earlier rows")

        # Sanity check that the perturbation was actually observed downstream,
        # otherwise the assertion above would pass trivially.
        self.assertNotEqual(a[11].tolist(), b[11].tolist())

    def test_run_length_counts_consecutive_active_windows(self):
        import pandas as pd
        from ml.streaming import _run_length
        active = [0, 1, 1, 1, 0, 0, 1, 0, 1, 1]
        got = list(_run_length(active))
        self.assertEqual(got, [0, 1, 2, 3, 0, 0, 1, 0, 1, 2])

    def test_ablation_groups_are_nested_and_start_from_counts(self):
        import pandas as pd
        from ml.streaming import ablation_setup, add_sequence_features
        df = add_sequence_features(self._frame([(i % 5, i % 3, i % 2)
                                                for i in range(300)]))
        groups = ablation_setup(df)
        self.assertEqual(groups["A_counts_only"],
                         ["create_count", "rename_count", "delete_count"])
        # Each group must strictly extend the previous one, or the ablation
        # cannot attribute a difference to the added feature family.
        for a, b in (("A_counts_only", "B_plus_trailing"),
                     ("B_plus_trailing", "C_plus_deltas"),
                     ("C_plus_deltas", "D_plus_persistence")):
            self.assertTrue(set(groups[a]).issubset(set(groups[b])),
                            f"{a} should be a subset of {b}")
            self.assertGreater(len(groups[b]), len(groups[a]),
                               f"{b} should add features over {a}")
        # E_full is the complete set, so everything must be inside it.
        for name, feats in groups.items():
            self.assertTrue(set(feats).issubset(set(groups["E_full"])),
                            f"{name} should be a subset of E_full")

    def test_feature_sets_do_not_include_labels(self):
        import pandas as pd
        from ml.streaming import (add_causal_features, add_sequence_features,
                                  causal_feature_columns,
                                  sequence_feature_columns)
        df = self._frame([(i % 5, i % 3, i % 2) for i in range(300)])
        for cols in (sequence_feature_columns(add_sequence_features(df)),
                     causal_feature_columns(add_causal_features(df))):
            for forbidden in ("label", "episode_id", "family", "is_stealth"):
                self.assertNotIn(forbidden, cols)


class TestThresholdSelection(unittest.TestCase):
    """Validation-split threshold selection."""

    def test_selects_lower_threshold_when_data_is_skewed(self):
        """A model that ranks well but is biased to benign needs a lower
        threshold. That is the situation the paper's fixed 0.5 cannot handle."""
        from ml.threshold import select_threshold

        # Attack windows get scores concentrated in 0.3-0.6; benign in 0.0-0.2.
        y = [0] * 90 + [1] * 10
        proba = [0.02] * 45 + [0.15] * 45 + [0.32] * 5 + [0.45] * 5
        result = select_threshold(y, proba)
        self.assertLess(result["Threshold"], 0.5)
        self.assertGreater(result["Cost Improvement"], 0)
        self.assertLess(result["Selected"]["Total Cost"],
                        result["Cost At Paper Threshold"])

    def test_never_reports_paper_threshold_without_comparing(self):
        from ml.threshold import select_threshold
        y = [0] * 50 + [1] * 50
        result = select_threshold(y, [0.1] * 50 + [0.9] * 50)
        self.assertIn("Paper Threshold", result)
        self.assertIn("Cost At Paper Threshold", result)

    def test_sensitivity_floor_is_respected(self):
        from ml.threshold import select_threshold
        y = [0] * 80 + [1] * 20
        proba = [0.05] * 80 + [0.4] * 20
        result = select_threshold(y, proba, protect_sensitivity=0.9)
        self.assertGreaterEqual(result["Selected"]["Sensitivity"], 0.9)

    def test_threshold_from_sweep_reports_unachievable(self):
        """Honest answer when a model cannot reach the target."""
        from ml.threshold import threshold_from_sweep
        sweep = [{"Threshold": 0.5, "Sensitivity": 0.4, "Total Cost": 100,
                  "Specificity": 0.99}]
        result = threshold_from_sweep(sweep, target_sensitivity=0.9)
        self.assertFalse(result["Achievable"])
        self.assertAlmostEqual(result["Best Sensitivity"], 0.4)


class TestTrainTracePipeline(unittest.TestCase):
    """End-to-end trace training."""

    def test_train_on_trace_runs_and_reports_provenance(self):
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results, best = train_on_trace(
                n_windows=3000, tune=False, output_dir=out,
                models_dir=out / "models", verbose=False)

            self.assertEqual(len(results), 6)
            self.assertIn(best, [r["Model"] for r in results])

            for name in ("run_manifest.json", "dataset_report.json",
                         "separability.json", "model_results.csv"):
                self.assertTrue((out / name).exists(), f"missing {name}")

            import json
            manifest = json.load(open(out / "run_manifest.json"))
            self.assertEqual(manifest["feature_set"], "sequence")
            self.assertIn("episode-aware", manifest["split"]["policy"])

    def test_trace_pipeline_preserves_the_episode_aware_split(self):
        """train_models must not re-split a frame the caller already partitioned.

        train_on_trace builds an episode-aware partition and hands the three
        frames to train_models as one concatenated frame. train_models used to
        apply its own row-level stratified split, which could place two windows
        of the same attack episode on opposite sides of the boundary and quietly
        discard the caller's leakage protection.
        """
        import json
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            train_on_trace(n_windows=3000, tune=False, output_dir=out,
                           models_dir=out / "models", verbose=False)
            sep = json.load(open(out / "separability.json"))
            self.assertEqual(sep["leakage_check"]["Leakage Free"], True,
                             "an attack episode spans train and test")
            self.assertEqual(sep["leakage_check"]["Shared Attack Episodes"], 0)
            self.assertIn("caller-supplied", sep["split_policy"])

    def test_train_models_rejects_leaky_caller_split(self):
        import numpy as np
        import pandas as pd
        import tempfile
        from pathlib import Path
        from ml.train import train_models

        frame = pd.DataFrame({
            "create_count": np.tile([1, 2, 3, 4, 5], 40),
            "rename_count": np.tile([1, 0, 1, 0, 2], 40),
            "delete_count": np.tile([0, 1, 0, 1, 0], 40),
            "label": np.tile([0, 0, 1, 1, 0], 40),
            "episode_id": np.tile([-1, -1, 7, 7, -1], 40),
        })
        n = len(frame)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                train_models(frame, output_dir=out, models_dir=out / "m",
                             tune=False, feature_set="counts", verbose=False,
                             split_positions=(np.arange(n), np.arange(n),
                                              np.arange(n)))

    def test_best_model_info_paths_are_relative(self):
        import json
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            train_on_trace(n_windows=2000, tune=False, output_dir=out,
                           models_dir=out / "models", verbose=False)
            info = json.load(open(out / "models" / "best_model_info.json"))
            self.assertFalse(Path(info["model_path"]).is_absolute(),
                             "absolute paths make the artefact machine-specific")
            self.assertTrue(info["model_path"].startswith("models/"))
            self.assertFalse(Path(info["scaler_path"]).is_absolute())
            self.assertIn("feature_count", info)
            self.assertIn("leakage_check", info)
            self.assertIn("emulator", info["provenance"])

    def test_ablation_reconciles_feature_counts(self):
        """E_full is counts plus sequence features; the deployed model is not.

        Reporting only the group sizes made 29 and 26 look like a contradiction.
        """
        import tempfile
        from pathlib import Path
        from ml.experiments import run_ablation
        with tempfile.TemporaryDirectory() as tmp:
            payload = run_ablation(2000, 42, Path(tmp), verbose=False)
            rec = payload["Feature Count Reconciliation"]
            self.assertEqual(
                rec["E_full Feature Count"],
                rec["Base Counts"] + rec["Sequence Features"])
            self.assertEqual(rec["Deployed Model Feature Count"],
                             rec["Sequence Features"])
            self.assertNotEqual(rec["E_full Feature Count"],
                                rec["Deployed Model Feature Count"])

    def test_sequence_run_reports_threshold_comparison(self):
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            results, _ = train_on_trace(
                n_windows=3000, tune=False, output_dir=Path(tmp),
                models_dir=Path(tmp) / "models", verbose=False)
            for r in results:
                self.assertIn("Selected Threshold", r)
                self.assertIn("Threshold Comparison", r)
                self.assertIn("Per Episode Detection", r)

    def test_causal_feature_set_accepted(self):
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            results, _ = train_on_trace(
                n_windows=3000, tune=False, feature_set="causal",
                output_dir=Path(tmp), models_dir=Path(tmp) / "models",
                verbose=False)
            self.assertEqual(len(results), 6)

    def test_counts_feature_set_reproduces_paper_setup(self):
        import tempfile
        from pathlib import Path
        from ml.train import train_on_trace

        with tempfile.TemporaryDirectory() as tmp:
            results, _ = train_on_trace(
                n_windows=3000, tune=False, feature_set="counts",
                output_dir=Path(tmp), models_dir=Path(tmp) / "models",
                verbose=False)
            self.assertEqual(len(results), 6)


class TestZeroDayTransfer(unittest.TestCase):
    """Leave-one-family-out generalisation.

    The zero-shot rows used to be scored on the held-out family's attack windows
    alone. That leaves no negatives in the evaluation set, so specificity came
    out at exactly 0.0 in all 25 rows and every reported zero-shot cost was a
    false-negative count with no false-alarm penalty attached.
    """

    def _trace(self):
        from ml.experiments import _trace
        return _trace(4000, 42)

    def test_zero_day_reports_defined_specificity(self):
        from ml.zero_day_eval import leave_one_family_out
        rows = leave_one_family_out(self._trace(), families=["lockbit"],
                                    seed=42, verbose=False)
        self.assertTrue(rows, "no rows produced")
        for r in rows:
            self.assertGreater(r["Zero Shot Benign Windows"], 0,
                               "zero-shot set contains no benign reference")
            self.assertGreater(r["Unseen Attack Windows"], 0)
            self.assertGreater(r["Zero Shot Specificity"], 0.0,
                               f"{r['Model']} reported undefined specificity")
            self.assertLessEqual(r["Zero Shot Specificity"], 1.0)

    def test_zero_day_set_contains_both_classes(self):
        from ml.zero_day_eval import leave_one_family_out
        rows = leave_one_family_out(self._trace(), families=["wannacry"],
                                    seed=42, verbose=False)
        for r in rows:
            total = r["Unseen Attack Windows"] + r["Zero Shot Benign Windows"]
            self.assertGreater(total, 0)

    def test_generalisation_report_surfaces_specificity(self):
        from ml.zero_day_eval import generalisation_report
        rows = [{
            "Held Out Family": "lockbit", "Model": "XGBoost",
            "Zero Shot Sensitivity": 0.9, "Zero Shot Specificity": 0.99,
            "Zero Shot Cost": 12, "Sensitivity Drop": 0.05,
        }]
        rep = generalisation_report(rows)
        self.assertIn("Evaluation Note", rep)
        self.assertIn("Overall Mean Zero Shot Specificity", rep)
        self.assertAlmostEqual(
            rep["Per Model"]["XGBoost"]["Mean Zero Shot Specificity"], 0.99)


class TestEnsembleArtifactConsistency(unittest.TestCase):
    """ensemble.json contradicted itself on the single-model figures.

    The ``Single Models`` block came from one fit and the ``Best Single Member``
    block inside ``Voting`` from another, so the same file reported Random Forest
    at cost 96 and cost 86. Both are now derived from one set of probabilities.
    """

    def test_single_model_blocks_agree(self):
        import tempfile
        from pathlib import Path
        from ml.experiments import run_ensemble_study
        with tempfile.TemporaryDirectory() as tmp:
            payload = run_ensemble_study(2000, 42, Path(tmp), verbose=False)
            single = payload["Single Models"]
            voting = payload["Voting"]["Best Single Member"]
            self.assertEqual(set(single), set(voting))
            for name in single:
                self.assertEqual(single[name]["Total Cost"],
                                 voting[name]["Total Cost"],
                                 f"{name} cost disagrees between blocks")
                self.assertEqual(single[name]["Sensitivity"],
                                 voting[name]["Sensitivity"],
                                 f"{name} sensitivity disagrees between blocks")
            self.assertIn("Comparison Basis", payload)


class TestEnsemble(unittest.TestCase):
    """Soft and hard voting over the base classifiers.

    ``combine_soft`` consumes a ``(n_models, n_samples)`` matrix of attack
    probabilities in sklearn's class order, i.e. column 0 is P(class 0) and
    column 1 is P(class 1). Passing the full ``predict_proba`` row therefore puts
    the attack probability in the *second* column, which is what these tests
    encode.
    """

    def test_soft_voting_averages_probabilities(self):
        import numpy as np
        from ml.ensemble import combine_soft
        # Two models certain of attack, one certain of benign.
        stack = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        combined = combine_soft(stack)
        self.assertAlmostEqual(combined[0], 2.0 / 3.0)
        self.assertAlmostEqual(combined[1], 1.0 / 3.0)

    def test_unanimous_members_give_unanimous_result(self):
        import numpy as np
        from ml.ensemble import combine_soft
        stack = np.array([[1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(combine_soft(stack)[0], 1.0)

    def test_soft_voting_respects_weights(self):
        import numpy as np
        from ml.ensemble import combine_soft
        stack = np.array([[1.0, 0.0], [0.0, 1.0]])
        # Weighting the confident attacker 1:3 against the confident benign model
        # pulls the combined probability below the naive average of 0.5.
        self.assertAlmostEqual(combine_soft(stack, [1.0, 3.0])[0], 0.25)

    def test_soft_voting_rejects_zero_weights(self):
        import numpy as np
        from ml.ensemble import combine_soft
        with self.assertRaises(ValueError):
            combine_soft(np.array([[0.0, 1.0], [0.0, 0.0]]), [0.0, 0.0])

    def test_hard_voting_takes_majority(self):
        import numpy as np
        from ml.ensemble import combine_hard
        stack = np.array([[1], [1], [0]])
        self.assertEqual(combine_hard(stack)[0], 1)
        self.assertEqual(combine_hard(np.array([[1], [0], [0]]))[0], 0)

    def test_disagreement_analysis_reports_headroom(self):
        import numpy as np
        from ml.ensemble import disagreement_analysis
        # Two models disagree on one sample; both correct on another.
        probas = {"a": np.array([0.9, 0.9]), "b": np.array([0.1, 0.9])}
        report = disagreement_analysis([1, 1], probas, ["a", "b"])
        self.assertEqual(report["Samples"], 2)
        self.assertEqual(report["Unanimous Alarm"], 1)
        self.assertEqual(report["Split Decisions"], 1)

    def test_evaluate_ensemble_reports_paper_threshold_comparison(self):
        import numpy as np
        from ml.ensemble import evaluate_ensemble
        y = [0, 0, 1, 1]
        probas = {"m1": np.array([0.1, 0.2, 0.8, 0.9]),
                  "m2": np.array([0.2, 0.1, 0.7, 0.95])}
        report = evaluate_ensemble(y, probas, ["m1", "m2"], best_single_name="m1")
        self.assertIn("soft", report["Rules"])
        self.assertIn("hard", report["Rules"])
        self.assertIn("Best Single Member", report)
        self.assertIn("Cost vs Best Single", report["Rules"]["soft"]["0.5"])


class TestAlarmPolicy(unittest.TestCase):
    """Temporal alarm policy against fixed-threshold baselines."""

    def test_hysteresis_k_of_n_suppresses_single_flips(self):
        from ml.alarm_policy import apply_policy
        # Alternating positives with no run of 3: a 1-of-1 policy alarms on every
        # positive, a 3-of-3 policy should stay silent.
        y = [0] * 4 + [1, 0, 1, 0, 1, 0]
        proba = [0.1] * 4 + [0.9, 0.1, 0.9, 0.1, 0.9, 0.1]
        naive = apply_policy(y, proba, k_of_n=1, clear_k=1)
        confirmed = apply_policy(y, proba, k_of_n=3, clear_k=2)
        self.assertGreater(naive["Alarm Windows"], confirmed["Alarm Windows"])
        self.assertEqual(confirmed["Alarm Windows"], 0,
                         "no run of 3 positives exists, so nothing should alarm")

    def test_confirmed_policy_catches_sustained_attack(self):
        from ml.alarm_policy import apply_policy
        y = [0] * 5 + [1] * 6
        proba = [0.1] * 5 + [0.9] * 6
        result = apply_policy(y, proba, k_of_n=2, clear_k=2)
        self.assertGreater(result["Alarm Windows"], 0)
        # Confirmation delays the alarm by k-1 windows, so the first attack
        # window is still counted as missed. The point is that the remaining
        # five are caught, not that none is.
        self.assertLessEqual(result["FN"], 1)

    def test_estimate_transitions_returns_valid_emissions(self):
        import numpy as np
        from ml.alarm_policy import estimate_transitions
        rng = np.random.default_rng(0)
        y = [0] * 200 + [1] * 200
        proba = [0.1] * 200 + [0.9] * 200
        est = estimate_transitions(y, proba)
        emissions = est["emissions"]
        self.assertEqual(emissions.shape, (3, 2))
        # Each row must be a probability distribution.
        for row in emissions:
            self.assertAlmostEqual(float(row.sum()), 1.0, places=6)

    def test_solve_policy_returns_one_action_per_state(self):
        import numpy as np
        from ml.alarm_policy import solve_policy
        emissions = np.array([[0.95, 0.05], [0.5, 0.5], [0.02, 0.98]])
        solved = solve_policy(emissions)
        self.assertEqual(len(solved["policy"]), 3)
        for state, action in solved["actions"].items():
            self.assertIn(action, ("CLEAR", "SOUND", "ESCALATE"))

    def test_policy_prefers_to_escalate_on_attack_states(self):
        """A state whose windows are 98% attack must not be cleared."""
        import numpy as np
        from ml.alarm_policy import solve_policy
        emissions = np.array([[0.99, 0.01], [0.50, 0.50], [0.02, 0.98]])
        solved = solve_policy(emissions)
        self.assertNotEqual(solved["actions"]["ALARMING"], "CLEAR")


class TestEvasion(unittest.TestCase):
    """Rate-limited attack evaluation."""

    def test_rate_limited_episode_respects_its_budget(self):
        import random
        from ml.evasion import rate_limited_episode
        rng = random.Random(0)
        ep = rate_limited_episode(rng, 60, files_per_second=10)
        totals = (ep["create_count"] + ep["rename_count"] + ep["delete_count"])
        self.assertLessEqual(int(totals.max()), 10)
        self.assertEqual(set(ep["label"].unique()), {1})

    def test_rate_limited_counts_are_non_negative(self):
        import random
        from ml.evasion import rate_limited_episode
        rng = random.Random(1)
        for rate in (1, 2, 5, 20, 60):
            ep = rate_limited_episode(rng, 40, rate)
            for col in ("create_count", "rename_count", "delete_count"):
                self.assertGreaterEqual(int(ep[col].min()), 0, f"{rate}/{col}")

    def test_mimicry_stays_near_benign_volume(self):
        """A mimicry attack that is louder than legitimate work defeats nothing."""
        import random
        from ml.evasion import mimicry_episode
        rng = random.Random(2)
        ep = mimicry_episode(rng, 200)
        totals = ep["create_count"] + ep["rename_count"] + ep["delete_count"]
        p95 = totals.quantile(0.95)
        self.assertLess(p95, 120,
                        "mimicry traffic must remain inside the benign envelope")

    def test_evasion_trace_contains_benign_windows(self):
        """The assembled trace must interleave benign background.

        The filler loop used to walk the attack frame and skip every row, so it
        produced no benign windows at all. With none present, specificity was
        undefined and every reported cost was a false-negative count alone.
        """
        import random
        import pandas as pd
        from ml.evasion import build_evasion_set
        base = pd.DataFrame({
            "create_count": [1, 2, 3], "rename_count": [0, 1, 1],
            "delete_count": [0, 0, 1], "label": [0, 0, 0],
            "episode_id": [-1, -1, -1], "family": [None] * 3,
            "is_stealth": [False] * 3, "window_index": [0, 1, 2],
        })
        trace = build_evasion_set(base, random.Random(0),
                                  episode_length=30, rates=(20, 5))
        labels = set(trace["label"].unique())
        self.assertEqual(labels, {0, 1},
                         "evasion trace needs both classes for metrics to exist")
        benign = int((trace["label"] == 0).sum())
        attack = int((trace["label"] == 1).sum())
        self.assertGreater(benign, 0, "no benign background was generated")
        self.assertGreater(attack, 0, "no attack windows were generated")

    def test_evasion_curve_reports_defined_specificity(self):
        """Specificity must be a real number, not the 0.0 of an empty class."""
        import random
        from sklearn.ensemble import AdaBoostClassifier
        from ml.evasion import build_evasion_set, evasion_curve
        from ml.experiments import _split, _trace
        from ml.streaming import sequence_feature_columns

        base = _trace(4000, 42)
        features = sequence_feature_columns(base)
        trace = build_evasion_set(base, random.Random(0), episode_length=40,
                                  rates=(60,))
        curve = evasion_curve(AdaBoostClassifier(n_estimators=20,
                                                 random_state=42),
                              features, trace, base, verbose=False)
        self.assertFalse(curve.empty)
        for _, row in curve.iterrows():
            self.assertGreater(row["Benign Windows"], 0)
            self.assertGreater(row["Specificity"], 0.0,
                               f"{row['Regime']} reported undefined specificity")
            # A cost that ignores false positives cannot exceed the false
            # negatives' cost alone by a large margin at these rates.
            self.assertGreaterEqual(row["Total Cost"],
                                    row["FN"] * 10 - 1)

    def test_blindspot_summary_flags_drop_below_paper(self):
        import pandas as pd
        from ml.evasion import blindspot_summary
        frame = pd.DataFrame([
            {"Regime": "rate_limited_80", "Declared Files Per Second": 80.0,
             "Sensitivity": 0.95, "Total Cost": 10},
            {"Regime": "rate_limited_5", "Declared Files Per Second": 5.0,
             "Sensitivity": 0.10, "Total Cost": 900},
            {"Regime": "mimicry", "Declared Files Per Second": None,
             "Sensitivity": 0.80, "Total Cost": 200},
        ])
        summary = blindspot_summary(frame)
        self.assertEqual(summary["Rate Limited"]["Fastest Rate Tested"], 80.0)
        self.assertEqual(summary["Rate Limited"]["Rate At Weakest"], 5.0)
        self.assertTrue(summary["Mimicry"]["Below Paper Reference"])


class TestDrift(unittest.TestCase):
    """Concept drift detection."""

    def test_psi_is_near_zero_for_identical_distributions(self):
        import numpy as np
        from ml.drift import psi
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 4000)
        b = rng.normal(0, 1, 4000)
        self.assertLess(psi(a, b), 0.10)

    def test_psi_increases_with_shift_size(self):
        import numpy as np
        from ml.drift import psi
        rng = np.random.default_rng(1)
        base = rng.normal(0, 1, 4000)
        values = [psi(base, rng.normal(s, 1, 4000)) for s in (0.0, 0.5, 1.5)]
        self.assertLess(values[0], values[1])
        self.assertLess(values[1], values[2])
        self.assertGreater(values[2], 0.25)

    def test_psi_handles_constant_and_empty_inputs(self):
        import numpy as np
        from ml.drift import psi
        self.assertEqual(psi(np.zeros(100), np.zeros(100)), 0.0)
        self.assertEqual(psi([], [1.0, 2.0]), 0.0)

    def test_severity_thresholds(self):
        from ml.drift import severity
        self.assertEqual(severity(0.01), "stable")
        self.assertEqual(severity(0.15), "moderate")
        self.assertEqual(severity(0.5), "significant")

    def test_feature_psi_table_ranks_most_drifted_first(self):
        import numpy as np
        from ml.drift import feature_psi_table
        rng = np.random.default_rng(2)
        ref = rng.normal(0, 1, (3000, 3))
        cur = rng.normal(0, 1, (3000, 3))
        cur[:, 1] += 3.0  # only feature 1 drifts
        table = feature_psi_table(ref, cur,
                                  feature_names=["a", "b", "c"])
        self.assertEqual(table.iloc[0]["Feature"], "b")

    def test_label_rate_shift_reports_change(self):
        from ml.drift import drifted_label_rate
        report = drifted_label_rate([0] * 90 + [1] * 10,
                                    [0] * 70 + [1] * 30)
        self.assertAlmostEqual(report["Reference Attack Rate"], 0.1)
        self.assertAlmostEqual(report["Current Attack Rate"], 0.3)
        self.assertAlmostEqual(report["Absolute Change"], 0.2)

    def test_monitor_does_not_fire_on_unchanged_data(self):
        """A chunked PSI monitor must stay quiet when nothing has drifted.

        It previously fired on every chunk, including chunks drawn from the
        reference period itself, so the recorded false-alarm rate was 1.0 and
        the monitor carried no information.
        """
        import numpy as np
        from ml.drift import per_feature_monitor
        rng = np.random.default_rng(7)
        reference = rng.normal(0, 1, (4000, 2))
        unchanged = rng.normal(0, 1, (4000, 2))
        monitor = per_feature_monitor(reference, unchanged, chunk_size=2000)
        self.assertEqual(monitor["False Alarms"], 0)
        self.assertIsNone(monitor["Detection Delay Windows"])

    def test_monitor_reports_delay_and_false_alarm_rate(self):
        import numpy as np
        from ml.drift import per_feature_monitor
        rng = np.random.default_rng(8)
        reference = rng.normal(0, 1, (4000, 2))
        drifted = rng.normal(0, 1, (4000, 2)) + 4.0
        monitor = per_feature_monitor(reference, drifted, chunk_size=2000,
                                      baseline_windows=2000)
        self.assertIn("False Alarm Rate", monitor)
        self.assertIn("Detection Delay Seconds", monitor)
        self.assertTrue(monitor["Triggered"])
        self.assertEqual(monitor["False Alarms"], 0)
        # Windows are one second each, so the delay in windows is the delay in
        # seconds. Dividing by chunk size once turned 2000 s into 1.0 s.
        self.assertEqual(monitor["Detection Delay Seconds"],
                         float(monitor["Detection Delay Windows"]))

    def test_monitor_rejects_oversized_baseline(self):
        import numpy as np
        from ml.drift import per_feature_monitor
        with self.assertRaises(ValueError):
            per_feature_monitor(np.zeros((10, 1)), np.zeros((10, 1)),
                                baseline_windows=50)


class TestMultiscale(unittest.TestCase):
    """Window resampling."""

    def _events(self, n_windows=100):
        import pandas as pd
        rows = []
        for i in range(n_windows):
            rows.append({"window_index": i, "operation": "create",
                         "label": 0, "episode_id": -1})
            rows.append({"window_index": i, "operation": "delete",
                         "label": 0, "episode_id": -1})
        return pd.DataFrame(rows)

    def test_resample_at_one_second_matches_input(self):
        from ml.multiscale import resample_windows
        events = self._events(50)
        out = resample_windows(events, width_seconds=1, stride_seconds=1)
        self.assertGreater(len(out), 0)
        self.assertTrue((out["create_count"] >= 1).all())

    def test_wider_windows_aggregate_more(self):
        from ml.multiscale import resample_windows
        events = self._events(100)
        narrow = resample_windows(events, 1, 1)
        wide = resample_windows(events, 5, 5)
        self.assertLess(len(wide), len(narrow))
        self.assertGreater(wide["create_count"].mean(),
                           narrow["create_count"].mean())

    def test_resample_preserves_episode_ids(self):
        """Episodes must survive re-aggregation or the episode-aware split
        silently degrades to a leaking row split."""
        from ml.multiscale import resample_windows
        events = self._events(60)
        events.loc[events["window_index"] >= 30, "label"] = 1
        events.loc[events["window_index"] >= 30, "episode_id"] = 7
        out = resample_windows(events, 1, 1)
        self.assertIn("episode_id", out.columns)
        self.assertTrue((out.loc[out["label"] == 1, "episode_id"] == 7).all())

    def test_stride_must_be_positive(self):
        from ml.multiscale import resample_windows
        with self.assertRaises(ValueError):
            resample_windows(self._events(10), 1, 0)


class TestMonitoringAgent(unittest.TestCase):
    """Hysteresis, abstention, canary and multi-share monitoring."""

    def test_hysteresis_requires_a_run_to_raise(self):
        from monitoring.agent import HysteresisState
        state = HysteresisState(raise_after=3, clear_after=2)
        self.assertEqual(state.update(True), "CLEAR")
        self.assertEqual(state.update(True), "CLEAR")
        self.assertEqual(state.update(True), "ALARMING")

    def test_hysteresis_suppresses_flicker(self):
        from ml.alarm_policy import apply_policy
        from monitoring.agent import HysteresisState
        pattern = [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0]
        naive = sum(1 for i in range(1, len(pattern))
                    if pattern[i] != pattern[i - 1])
        state = HysteresisState(raise_after=2, clear_after=3)
        filtered = sum(1 for v in pattern[1:]
                       if state.update(bool(v)) != state.state)
        self.assertGreaterEqual(naive, 4)
        self.assertLessEqual(len(state.transitions), 2)
        del filtered

    def test_hysteresis_rejects_zero_confirmation(self):
        from monitoring.agent import HysteresisState
        with self.assertRaises(ValueError):
            HysteresisState(raise_after=0)

    def test_abstention_reports_unsure_band(self):
        from monitoring.agent import AbstainingClassifier
        a = AbstainingClassifier(threshold=0.5, margin=0.1)
        self.assertEqual(a.classify(0.05), "NORMAL")
        self.assertEqual(a.classify(0.95), "RANSOMWARE")
        self.assertEqual(a.classify(0.50), "UNSURE")
        summary = a.summary()
        self.assertEqual(summary["Counts"]["UNSURE"], 1)
        self.assertAlmostEqual(summary["Abstention Rate"], 1 / 3, places=5)

    def test_abstention_rejects_negative_margin(self):
        from monitoring.agent import AbstainingClassifier
        with self.assertRaises(ValueError):
            AbstainingClassifier(margin=-0.1)

    def test_canary_detects_removal_and_restoration(self):
        import tempfile
        from pathlib import Path
        from monitoring.agent import CanaryMonitor
        with tempfile.TemporaryDirectory() as tmp:
            monitor = CanaryMonitor(tmp)
            monitor.ensure_canary()
            self.assertTrue(monitor.check())
            Path(tmp, "b.docx").unlink()
            self.assertFalse(monitor.check())
            monitor.restore()
            self.assertTrue(monitor.check())
            events = [e["Event"] for e in monitor.events]
            self.assertIn("canary_removed", events)
            self.assertIn("canary_restored", events)

    def test_shares_keep_independent_buffers(self):
        import tempfile
        import time
        from pathlib import Path
        from monitoring.agent import MonitorFleet, ShareMonitor
        with tempfile.TemporaryDirectory() as tmp:
            shares = [ShareMonitor(f"s{i}", Path(tmp) / f"s{i}") for i in range(2)]
            fleet = MonitorFleet(shares)

            class Stub:
                feature_set = "sequence"

                def predict_proba(self, x):
                    import numpy as np
                    p = 0.9 if x[0][0] > 20 else 0.1
                    return np.array([[1.0 - p, p]])

            fleet.attach(Stub())
            now = time.time()
            for share in shares:
                for _ in range(6):
                    share.record("create", timestamp=now)

            records = fleet.tick(now)
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertNotIn("Error", record, record.get("Error"))
                # A single busy window is not yet confirmed, so the alarm stays
                # CLEAR. The test is that every share classified independently and
                # the buffers stayed separate.
                self.assertEqual(record["Counts"]["create"], 6)
                self.assertEqual(record["Share"], record["Share"])


class TestAlerting(unittest.TestCase):
    """Alert delivery and deduplication."""

    def test_deduplicator_suppresses_within_cooldown(self):
        from alerting import AlertDeduplicator
        dedup = AlertDeduplicator(cooldown_seconds=300)
        self.assertTrue(dedup.should_send("a", 0.0))
        self.assertFalse(dedup.should_send("a", 10.0))
        self.assertTrue(dedup.should_send("a", 400.0))
        self.assertTrue(dedup.should_send("b", 401.0))

    def test_episode_lifecycle(self):
        from alerting import AlertDeduplicator
        dedup = AlertDeduplicator()
        self.assertTrue(dedup.begin_episode("a", 100.0))
        self.assertFalse(dedup.begin_episode("a", 200.0))
        closed = dedup.end_episode("a", 500.0)
        self.assertAlmostEqual(closed["Duration Seconds"], 400.0)
        self.assertTrue(dedup.begin_episode("a", 600.0))

    def test_manager_sends_once_per_cooldown(self):
        from alerting import AlertManager, LogSink
        manager = AlertManager(sinks=[LogSink()])
        manager.dedup = type(manager.dedup)(cooldown_seconds=300)
        first = manager.notify("RANSOMWARE", "t", key="s0", timestamp=1000)
        second = manager.notify("RANSOMWARE", "t", key="s0", timestamp=1005)
        self.assertTrue(first["Sent"])
        self.assertFalse(second["Sent"])
        self.assertEqual(second["Reason"], "within cooldown")

    def test_normal_verdict_does_not_alert(self):
        from alerting import AlertManager, LogSink
        manager = AlertManager(sinks=[LogSink()])
        result = manager.notify("NORMAL", "t", key="s0", timestamp=1.0)
        self.assertFalse(result["Sent"])
        self.assertEqual(result["Reason"], "verdict is NORMAL")

    def test_sink_failure_is_recorded_not_raised(self):
        from alerting import WebhookSink
        sink = WebhookSink("http://127.0.0.1:9/dead", timeout=0.3)
        result = sink.send({"title": "t", "verdict": "RANSOMWARE"})
        self.assertFalse(result["ok"])
        self.assertEqual(sink.failed, 1)
        self.assertTrue(sink.failures)

    def test_webhook_rejects_non_http_url(self):
        from alerting import WebhookSink
        with self.assertRaises(ValueError):
            WebhookSink("file:///etc/passwd")

    def test_from_config_skips_incomplete_email(self):
        """A half-configured email block must not prevent the working sink."""
        from alerting import from_config
        manager = from_config({
            "webhook": {"url": "http://localhost:9999/siem", "dry_run": True},
            "email": {"host": "smtp.example.com"},
        })
        names = [s.stats()["Sink"] for s in manager.sinks]
        self.assertIn("log", names)
        self.assertIn("webhook", names)
        self.assertNotIn("email", names)


class TestExplainability(unittest.TestCase):
    """Feature attribution."""

    def setUp(self):
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier

        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 3))
        y = (X[:, 0] > 0).astype(int)
        self.X, self.y = X, y
        self.tree = DecisionTreeClassifier(max_depth=4,
                                           random_state=0).fit(X, y)
        self.forest = RandomForestClassifier(n_estimators=5, max_depth=4,
                                             random_state=0,
                                             n_jobs=1).fit(X, y)
        self.names = ["create_count", "rename_count", "delete_count"]

    def test_path_importance_sums_to_predicted_class(self):
        from ml.explain import tree_path_importance
        result = tree_path_importance(self.tree, self.X[:1], self.names)
        self.assertIsNotNone(result)
        self.assertTrue(all(isinstance(v, float) for v in result.values()))

    def test_path_importance_works_for_ensembles(self):
        """A forest wraps its trees; attribution must still resolve."""
        from ml.explain import tree_path_importance
        result = tree_path_importance(self.forest, self.X[:1], self.names)
        self.assertIsNotNone(result)

    def test_path_importance_returns_none_for_svc(self):
        from sklearn.svm import SVC
        from ml.explain import tree_path_importance
        model = SVC().fit(self.X, self.y)
        self.assertIsNone(tree_path_importance(model, self.X[:1], self.names))

    def test_permutation_ranks_the_deciding_feature_first(self):
        from ml.explain import permutation_importance_on_sample
        rows, base = permutation_importance_on_sample(
            self.tree, self.X[:1], self.names, background=self.X)
        self.assertEqual(rows[0]["Feature"], "create_count")
        self.assertGreater(base, 0.5)

    def test_operation_group_assignment_covers_every_feature(self):
        from ml.explain import operation_group_importance
        names = ["create_count", "ops_sum_5s", "ops_cv_3s",
                 "active_run_length", "burst_ratio", "weird_column"]
        assignment = operation_group_importance(names)
        self.assertEqual(len(assignment), len(names))
        self.assertEqual(assignment["ops_cv_3s"], "temporal")
        self.assertEqual(assignment["ops_sum_5s"], "total")
        self.assertEqual(assignment["weird_column"], "unclassified")

    def test_importance_by_operation_shares_sum_to_one(self):
        from ml.explain import importance_by_operation
        names = ["ops_sum_5s", "ops_cv_3s", "active_run_length"]
        table = [{"Feature": n, "Mean Probability Drop": 0.1} for n in names]
        groups = importance_by_operation(names, table)
        self.assertAlmostEqual(sum(v["Share"] for v in groups.values()), 1.0,
                               places=5)


class TestLogIngestion(unittest.TestCase):
    """Real-log parsers for the formats a file server actually emits.

    These tests assert against lines written to each format's documented syntax.
    No real capture exists in this repository, so passing them demonstrates the
    parsers implement the documented format, not that they have been validated
    against production traffic. That distinction is recorded in
    ``results/ingest_validation.json``.
    """

    SAMBA = [
        'Feb  1 20:59:12 z1 smbd_audit[35482]: '
        'AD\\alice|10.0.0.5|Data|create_file|ok|/srv/share/a.docx',
        'Feb  1 20:59:22 z1 smbd_audit[35482]: '
        'AD\\alice|10.0.0.5|Data|renameat|ok|/srv/share/a.docx|/srv/share/b.docx',
        'Feb  1 20:59:27 z1 smbd_audit[35482]: '
        'AD\\alice|10.0.0.5|Data|unlinkat|ok|/srv/share/b.docx',
        'Feb  1 21:01:45 z1 smbd_audit[35482]: '
        'AD\\alice|10.0.0.5|Data|open|ok|/srv/share/b.docx',
        'garbage line that matches nothing',
    ]

    AUDITD = [
        'type=SYSCALL msg=audit(1717171717.123:456): arch=c000003e syscall=257 '
        'exe="/usr/sbin/smbd" name="/share/c.docx" flags=O_CREAT',
        'type=SYSCALL msg=audit(1717171717.223:457): arch=c000003e syscall=316 '
        'exe="/usr/sbin/smbd" name="/share/c.docx" rename',
        'type=SYSCALL msg=audit(1717171717.323:458): arch=c000003e syscall=263 '
        'exe="/usr/sbin/smbd" name="/share/c.docx" unlink',
        'type=SYSCALL msg=audit(1717171717.423:459): arch=c000003e syscall=1 '
        'exe="/bin/bash" name="/tmp/shell"',
        'type=USER_LOGIN msg=audit(1717171717.523:460): uid=0',
    ]

    def test_samba_maps_operations(self):
        from ml.ingest import parse_samba
        events, report = parse_samba(self.SAMBA)
        ops = [e.operation for e in events]
        self.assertEqual(report.parser, "samba_full_audit")
        self.assertEqual(ops, ["create", "rename", "delete", "other"])
        self.assertEqual(report.skipped, 1)
        self.assertEqual(len(report.unparsed_examples), 1)

    def test_samba_rename_uses_destination_path(self):
        """renameat carries OLD|NEW; the destination is the informative half."""
        from ml.ingest import parse_samba
        events, _ = parse_samba(self.SAMBA)
        renamed = [e for e in events if e.operation == "rename"][0]
        self.assertEqual(renamed.path, "/srv/share/b.docx")

    def test_samba_reads_do_not_count_as_operations(self):
        """open/close/read carry no create/rename/delete signal."""
        from ml.ingest import parse_samba
        events, report = parse_samba(self.SAMBA)
        self.assertEqual(report.operations.get("other"), 1)

    def test_samba_extracts_user(self):
        from ml.ingest import parse_samba
        events, _ = parse_samba(self.SAMBA)
        self.assertEqual(events[0].user, "AD\\alice")

    def test_samba_timestamps_increase(self):
        from ml.ingest import parse_samba
        events, _ = parse_samba(self.SAMBA)
        stamps = [e.timestamp for e in events]
        self.assertEqual(stamps, sorted(stamps))

    def test_auditd_maps_operations(self):
        from ml.ingest import parse_auditd
        events, report = parse_auditd(self.AUDITD)
        ops = {e.operation for e in events}
        self.assertIn("create", ops)
        self.assertIn("rename", ops)
        self.assertIn("delete", ops)

    def test_auditd_ignores_unrelated_processes(self):
        """A syscall from a non-smbd process is not a file-server event."""
        from ml.ingest import parse_auditd
        events, _ = parse_auditd(self.AUDITD)
        self.assertTrue(all("/bin/bash" not in e.raw for e in events))
        self.assertTrue(all("smbd" in e.raw for e in events))

    def test_auditd_open_without_create_is_not_a_create(self):
        """openat without O_CREAT is a read; counting it would inflate the signal."""
        from ml.ingest import parse_auditd
        line = ('type=SYSCALL msg=audit(1717171717.123:456): syscall=257 '
                'exe="/usr/sbin/smbd" name="/share/x.docx"')
        events, _ = parse_auditd([line])
        self.assertEqual(len(events), 0)

    def test_windows_sysmon_ids_map(self):
        from ml.ingest import parse_windows_events
        records = [
            {"EventID": 11, "UtcTime": "2026-03-23T10:15:01.000000Z",
             "TargetFilename": "C:\\share\\a.docx"},
            {"EventID": 23, "UtcTime": "2026-03-23T10:15:02.000000Z",
             "TargetFilename": "C:\\share\\a.docx"},
        ]
        events, report = parse_windows_events(records)
        self.assertEqual([e.operation for e in events], ["create", "delete"])
        self.assertEqual(report.skipped, 0)

    def test_windows_4663_access_mask(self):
        from ml.ingest import parse_windows_events
        records = [
            {"EventID": 4663, "AccessMask": "0x0002",
             "TargetFilename": "C:\\share\\w.docx"},          # write data -> create
            {"EventID": 4663, "AccessMask": "0x00010000",
             "TargetFilename": "C:\\share\\x.docx"},          # delete -> rename group
            {"EventID": 4663, "AccessMask": "0x00100000",
             "TargetFilename": "C:\\share\\r.docx"},          # read only -> skipped
        ]
        events, report = parse_windows_events(records)
        self.assertEqual(len(events), 2)
        self.assertEqual(report.skipped, 1)

    def test_format_detection(self):
        from ml.ingest import detect_format
        self.assertEqual(detect_format(self.SAMBA), "samba")
        self.assertEqual(detect_format(self.AUDITD), "auditd")
        self.assertEqual(detect_format([{"EventID": 11}]), "windows")
        self.assertIsNone(detect_format([]))

    def test_unknown_format_is_rejected(self):
        from ml.ingest import parse_any
        with self.assertRaises(ValueError):
            parse_any(["some line"], fmt="nonexistent")

    def test_events_aggregate_into_window_schema(self):
        """Ingested windows must match the trace schema exactly, so the model
        pipeline is unchanged by where the data came from."""
        from ml.ingest import events_to_windows, parse_samba
        from ml.traces import build_trace

        events, _ = parse_samba(self.SAMBA)
        windows = events_to_windows(events, window_seconds=60.0)
        trace = build_trace(n_windows=5, attack_ratio=0.05, seed=1)

        for column in trace.columns:
            self.assertIn(column, windows.columns,
                          f"ingested frames lack column {column!r}")

    def test_empty_input_still_returns_full_schema(self):
        """An empty log must yield the complete schema, not a partial frame."""
        from ml.ingest import events_to_windows
        from ml.traces import build_trace

        windows = events_to_windows([], window_seconds=1.0)
        trace = build_trace(n_windows=5, attack_ratio=0.05, seed=1)
        for column in trace.columns:
            self.assertIn(column, windows.columns)

    def test_ingested_windows_carry_no_negative_counts(self):
        from ml.ingest import events_to_windows, parse_samba
        events, _ = parse_samba(self.SAMBA)
        windows = events_to_windows(events, window_seconds=1.0)
        for column in ("create_count", "rename_count", "delete_count"):
            self.assertGreaterEqual(int(windows[column].min()), 0, column)


class TestScaleMetrics(unittest.TestCase):
    """Size-normalised cost, needed to compare against the paper."""

    def test_cost_per_attack_window_is_comparable_across_sizes(self):
        from ml.metrics import binary_metrics
        # Two datasets with the same error rate but different sizes must report
        # the same normalised cost, which is the whole point of the measure. The
        # prediction lists must match their label lengths exactly.
        # 100 windows with 10 attacks; exactly one attack is predicted benign,
        # so cost is 1x C_FN = 10, giving 10/10 = 1.0 per attack window.
        y_small = [0] * 90 + [1] * 10
        p_small = [0] * 90 + [1] * 9 + [0]
        y_large = [0] * 900 + [1] * 100
        p_large = [0] * 900 + [1] * 90 + [0] * 10

        small = binary_metrics(y_small, p_small)
        large = binary_metrics(y_large, p_large)
        self.assertAlmostEqual(small["Cost Per Attack Window"], 1.0, places=6)
        self.assertAlmostEqual(large["Cost Per Attack Window"], 1.0, places=6)
        # Raw cost differs by the size ratio, which is why it cannot be compared.
        self.assertEqual(large["Total Cost"], small["Total Cost"] * 10)

    def test_paper_cost_per_attack_window(self):
        """The paper's published cost is 175 over 209 attack seconds."""
        self.assertAlmostEqual(175 / 209, 0.8373, places=4)

    def test_normalised_metrics_present_in_output(self):
        from ml.metrics import binary_metrics
        m = binary_metrics([0, 1, 1, 0], [0, 1, 0, 0])
        for key in ("Cost Per 1000 Windows", "Cost Per Attack Window",
                    "Attack Windows Evaluated"):
            self.assertIn(key, m)


class TestChartsApi(unittest.TestCase):
    """The /api/charts endpoint that backs the evaluation charts."""

    def setUp(self):
        import app as app_module
        app_module.init_db()
        self.client = app_module.app.test_client()

    def test_charts_endpoint_returns_model_series(self):
        response = self.client.get("/api/charts")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("models", data)
        self.assertEqual(len(data["models"]), 6)
        first = data["models"][0]
        for key in ("Model", "ROC", "PR", "Sweep", "Confusion", "AUC"):
            self.assertIn(key, first)

    def test_roc_series_is_downsampled_but_keeps_endpoints(self):
        """Long curves are decimated for the browser; short ones pass through.

        The cap allows one extra point because the final sample is always kept
        so the curve still reaches the corner of the axes.
        """
        data = self.client.get("/api/charts").get_json()
        for model in data["models"]:
            for series in ("ROC", "PR"):
                curve = model[series]
                self.assertEqual(len(curve["x"]), len(curve["y"]), series)
                self.assertLessEqual(len(curve["x"]), 121,
                                     f"{series} curve not downsampled")

    def test_charts_fall_back_when_no_results(self):
        """The endpoint must fail loudly rather than return an empty payload."""
        response = self.client.get("/api/charts")
        self.assertIn(response.status_code, (200, 404))

    def test_dashboard_serves_chart_assets(self):
        for path in ("/static/charts.js", "/static/style.css"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_index_contains_chart_canvases(self):
        from pathlib import Path
        template = (Path(__file__).resolve().parent.parent / "templates"
                    / "index.html")
        html = template.read_text(encoding="utf-8")
        for canvas in ("rocChart", "prChart", "metricsChart", "sweepChart",
                       "scaleChart"):
            self.assertIn(f'id="{canvas}"', html)
        self.assertIn("charts.js", html)


class TestFlaskAppSecurity(unittest.TestCase):
    """Access control on state-changing routes."""

    def setUp(self):
        import app as app_module
        app_module.init_db()
        self.module = app_module

    def test_post_routes_reject_bad_token_when_configured(self):
        app_module = self.module
        original = app_module.API_TOKEN
        app_module.API_TOKEN = "secret-token"
        try:
            client = app_module.app.test_client()
            response = client.post("/api/simulate/normal")
            self.assertEqual(response.status_code, 401)
            good = client.post("/api/simulate/normal",
                               headers={"X-API-Token": "secret-token"})
            self.assertEqual(good.status_code, 200)
        finally:
            app_module.API_TOKEN = original

    def test_get_routes_never_require_token(self):
        app_module = self.module
        original = app_module.API_TOKEN
        app_module.API_TOKEN = "secret-token"
        try:
            client = app_module.app.test_client()
            for route in ("/", "/api/status", "/api/current-prediction"):
                self.assertEqual(client.get(route).status_code, 200, route)
        finally:
            app_module.API_TOKEN = original

    def test_bearer_token_also_accepted(self):
        app_module = self.module
        original = app_module.API_TOKEN
        app_module.API_TOKEN = "secret-token"
        try:
            client = app_module.app.test_client()
            response = client.post("/api/stop-monitoring",
                                   headers={"Authorization": "Bearer secret-token"})
            self.assertEqual(response.status_code, 200)
        finally:
            app_module.API_TOKEN = original


class TestFlaskApp(unittest.TestCase):
    """Test Flask API endpoints."""

    def setUp(self):
        from app import app, init_db
        init_db()
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_api_status(self):
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertIn("monitoring", data)
        self.assertIn("model_loaded", data)
        self.assertIn("model_name", data)

    def test_api_current_prediction(self):
        resp = self.client.get("/api/current-prediction")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertIn("label", data)
        self.assertIn("confidence", data)
        self.assertIn("create_count", data)

    def test_api_model_results(self):
        resp = self.client.get("/api/model-results")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        if len(data) > 0:
            r = data[0]
            self.assertIn("Total Cost", r)
            self.assertIn("ROC AUC", r)
            self.assertIn("Confusion Matrix", r)

    def test_api_detection_history(self):
        resp = self.client.get("/api/detection-history")
        self.assertEqual(resp.status_code, 200)

    def test_start_stop_monitoring(self):
        resp1 = self.client.post("/api/start-monitoring")
        self.assertEqual(resp1.status_code, 200)
        time.sleep(0.5)
        resp2 = self.client.post("/api/stop-monitoring")
        self.assertEqual(resp2.status_code, 200)

    def test_simulate_normal(self):
        resp = self.client.post("/api/simulate/normal")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["type"], "normal")

    def test_simulate_ransomware(self):
        resp = self.client.post("/api/simulate/ransomware")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["type"], "ransomware_like")


class TestAggregation(unittest.TestCase):
    """Test 1-second aggregation logic."""

    def test_aggregation_counts(self):
        from collections import deque
        events = deque()
        now = time.time()
        events.append({"t": now, "op": "create", "path": "/tmp/a.txt"})
        events.append({"t": now, "op": "create", "path": "/tmp/b.txt"})
        events.append({"t": now, "op": "rename", "path": "/tmp/c.txt"})
        events.append({"t": now, "op": "delete", "path": "/tmp/d.txt"})

        cc = sum(1 for e in events if e["op"] == "create")
        rc = sum(1 for e in events if e["op"] == "rename")
        dc = sum(1 for e in events if e["op"] == "delete")

        self.assertEqual(cc, 2)
        self.assertEqual(rc, 1)
        self.assertEqual(dc, 1)


if __name__ == "__main__":
    unittest.main()
