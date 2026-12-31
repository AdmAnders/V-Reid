"""CPU-only tests for the default VRU Gallery1 evaluation profile."""
import importlib.util
import importlib
import sys
import types
from pathlib import Path
import unittest
import numpy as np

# Test the pure NumPy helpers without initializing Torch or the model.
path = Path(__file__).resolve().parents[1] / "opvreid/evaluation/profiles.py"
spec = importlib.util.spec_from_file_location("evaluation_profiles", path)
profiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profiles)


class ProfileTests(unittest.TestCase):
    def test_profile_requires_actual_1200(self):
        cfg = {"test_sets": [1200, 2400, 8000], "protocol": "query1", "trials": 10}
        updated, sizes = profiles.resolve_test_profile("vru", None, cfg, "gasnet1200")
        self.assertEqual(sizes, [1200])
        self.assertEqual(updated["protocol"], "feature_gallery1")
        self.assertEqual(updated["metric_mode"], "gasnet")
        self.assertEqual(updated["trials"], 1)
        self.assertEqual(cfg["protocol"], "query1")  # caller's config unchanged
        with self.assertRaises(ValueError):
            profiles.resolve_test_profile("vru", ["8000"], cfg, "gasnet1200")
        with self.assertRaises(ValueError):
            profiles.resolve_test_profile("vehicleid", None, cfg, "gasnet1200")
        _, normal = profiles.resolve_test_profile("vru", ["8000"], cfg, "standard")
        self.assertEqual(normal, [8000])

    def test_vru_defaults_and_legacy_opt_in(self):
        root = path.parents[2]
        spec = importlib.util.spec_from_file_location("eval_config", root / "opvreid/config.py")
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)
        cfg = config.get_config("vru")
        self.assertEqual(cfg["protocol"], "feature_gallery1")
        self.assertEqual(cfg["test_sets"], [1200])
        self.assertEqual(cfg["eval_set"], 1200)
        self.assertEqual(cfg["trials"], 1)
        self.assertEqual(cfg["metric_mode"], "gasnet")
        resolved, sizes = profiles.resolve_test_profile("vru", None, cfg)
        self.assertEqual(sizes, [1200])
        self.assertEqual(resolved["eval_set"], 1200)
        self.assertEqual(resolved["eval_profile"], "gasnet1200")
        self.assertEqual(profiles.evaluation_label(1200, resolved["eval_profile"]), "Evaluation")
        for override in ({"protocol": "query1"}, {"test_sets": [8000]}, {"eval_set": 8000}, {"trials": 10}):
            with self.assertRaises(ValueError):
                profiles.resolve_test_profile("vru", None, cfg, overrides=override)
        legacy = config.get_config(profiles.profile_config_name("vru", None, "standard"))
        legacy, sizes = profiles.resolve_test_profile("vru", None, legacy, "standard")
        self.assertEqual(sizes, [1200, 2400, 8000])
        self.assertEqual(legacy["protocol"], "query1")
        self.assertEqual(legacy["trials"], 10)
        self.assertEqual(legacy["metric_mode"], "standard")
        self.assertEqual(profiles.default_profile("vehicleid"), "standard")

    def test_full_synthetic_gallery1_evaluation(self):
        # Import the real protocol/metric modules without the PyTorch inference package.
        package = types.ModuleType("_cpu_eval")
        package.__path__ = [str(path.parent)]
        sys.modules[package.__name__] = package
        protocols = importlib.import_module("_cpu_eval.protocols")

        class Array(np.ndarray):
            def t(self):
                return self.T
            def numpy(self):
                return np.asarray(self)

        rng = np.random.default_rng(12)
        centers = rng.normal(size=(1200, 32))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        features = np.repeat(centers, 3, axis=0).astype(np.float32).view(Array)
        records = [{"pid": i, "camid": 0, "name": f"{i}-{j}.jpg"}
                   for i in range(1200) for j in range(3)]
        class Dataset:
            name = "vru"
            def test(self, size):
                if size != 1200:
                    raise AssertionError(f"Unexpected subset {size}")
                return records
        cfg, _ = profiles.resolve_test_profile("vru", None, {"rerank": None, "max_rerank": 45000})
        calls = []
        def feat_fn(recs):
            calls.append(len(recs))
            return features
        res = protocols.evaluate_test_set(feat_fn, Dataset(), 1200, cfg, log=lambda _: None)
        self.assertEqual(calls, [3600])
        self.assertEqual(len(res["trials"]), 1)
        self.assertIsNone(res["std"])
        trial = res["trials"][0]
        self.assertEqual(trial["gallery_images"], 1200)
        self.assertEqual(trial["query_images"], 2400)
        self.assertEqual(trial["evaluated_subset"], 1200)
        self.assertEqual(trial["evaluated_identities"], 1200)
        self.assertEqual(trial["gallery_selection"], "nearest_normalized_feature_center")
        self.assertEqual(trial["without_reranking"]["valid_queries"], 2400)
        self.assertEqual(trial["without_reranking"]["invalid_queries"], 0)
        self.assertGreaterEqual(trial["without_reranking"]["mAP"], trial["without_reranking"]["rank1"])
        out = protocols.format_result(profiles.evaluation_label(1200, "gasnet1200"), res)
        self.assertNotIn("test-1200", out)
        self.assertNotIn("±", out)
        with self.assertRaises(ValueError):
            protocols.evaluate_test_set(feat_fn, Dataset(), 8000, cfg)

    def test_feature_gallery_is_disjoint_and_deterministic(self):
        records = [{"pid": i} for i in [5, 5, 5, 2, 2, 2]]
        feats = np.array([[1, 0], [1, 1], [0, 1], [-1, 0], [-1, -1], [0, -1]], np.float32)
        q, g = profiles.feature_gallery1(records, feats)
        self.assertEqual(set(g), {1, 4})
        self.assertEqual(set(q), {0, 2, 3, 5})
        self.assertFalse(set(q) & set(g))

    def test_gasnet_keeps_same_name_camera_and_id(self):
        q = {"pid": np.array([7, 2, 99]), "name": np.array(["a", "x", "z"]), "cam": np.zeros(3)}
        g = {"pid": np.array([7, 2, 7]), "name": np.array(["a", "y", "b"]), "cam": np.zeros(3)}
        d = np.array([[0., 1., 2.], [0., 1., 3.], [0., 1., 2.]])
        st = {"valid": 0, "ap": 0., "cmc": np.zeros(3)}
        profiles.gasnet_accumulate(d, q, g, st)
        self.assertEqual(st["valid"], 2)
        self.assertEqual(st["invalid"], 1)
        np.testing.assert_allclose(st["cmc"] / 2, [0.5, 1, 1])
        self.assertAlmostEqual(st["ap"] / 2, ((1 + 2/3)/2 + 1/2)/2)


    def test_matches_reference_gasnet_formula_with_ties(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            qids = rng.integers(0, 12, 31)
            gids = rng.integers(0, 10, 40)
            d = rng.integers(0, 5, (len(qids), len(gids))).astype(float)
            expected_ap, expected_cmc = [], []
            for row in (gids[np.argsort(d, axis=1)] == qids[:, None]).astype(np.int32):
                if not np.any(row):
                    continue
                c = row.cumsum()
                expected_cmc.append(np.minimum(c, 1))
                expected_ap.append(np.sum((c / np.arange(1, len(row) + 1)) * row) / row.sum())
            st = {"ap": 0., "valid": 0, "cmc": np.zeros(len(gids))}
            profiles.gasnet_accumulate(d, {"pid": qids}, {"pid": gids}, st)
            self.assertEqual(st["valid"], len(expected_ap))
            self.assertEqual(st["invalid"], len(qids) - len(expected_ap))
            self.assertAlmostEqual(st["ap"] / st["valid"], np.mean(expected_ap))
            np.testing.assert_allclose(st["cmc"] / st["valid"], np.mean(expected_cmc, axis=0))

if __name__ == "__main__":
    unittest.main()

