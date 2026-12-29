"""Phase 5 unit and integration tests for independent sequential client training."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.cnn1d import build_model_from_config, load_checkpoint
from src.partitioning import ClientPartitionView
from src.training.client_trainer import (
    check_model_compatibility,
    clone_state_dict_cpu,
    run_independent_clients_experiment,
    state_dict_sha256,
)
from src.training.local_trainer import set_deterministic_seed

REPORTS_DIR = ROOT / "reports"
MODEL_CFG = {
    "num_features": 69,
    "num_classes": 7,
    "conv_channels": [16, 32],
    "kernel_size": 3,
    "adaptive_pool_output_size": 2,
    "fc_hidden_dim": 16,
    "dropout": 0.1,
}
CLASS_NAMES = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
FEATURES = [f"f_{i}" for i in range(69)]


class TestPhase5ClientTrainingUnit(unittest.TestCase):
    def test_independent_init_missing_classes_and_determinism(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            X_tr = rng.normal(size=(160, 69)).astype(np.float32)
            # Intentionally create clients with MISSING classes (client 0 lacks 4,5,6; client 1 lacks 0,1,2)
            y_tr = np.array([0] * 40 + [1] * 40 + [2] * 20 + [3] * 20 + [4] * 20 + [5] * 10 + [6] * 10, dtype=np.int8)
            X_va = rng.normal(size=(60, 69)).astype(np.float32)
            y_va = np.array([0] * 20 + [1] * 10 + [2] * 10 + [3] * 10 + [5] * 10, dtype=np.int8)

            np.save(tdir / "X_tr.npy", X_tr)
            np.save(tdir / "y_tr.npy", y_tr)
            np.save(tdir / "X_va.npy", X_va)
            np.save(tdir / "y_va.npy", y_va)

            c0_tr = np.arange(0, 80, dtype=np.int64)   # only classes 0, 1
            c1_tr = np.arange(80, 160, dtype=np.int64) # only classes 2, 3, 4, 5, 6
            c0_va = np.arange(0, 30, dtype=np.int64)   # only classes 0, 1
            c1_va = np.arange(30, 60, dtype=np.int64)  # only classes 2, 3, 5

            tvs = [
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", c0_tr, 0),
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", c1_tr, 1),
            ]
            vvs = [
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", c0_va, 0),
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", c1_va, 1),
            ]

            res1 = run_independent_clients_experiment(
                MODEL_CFG, tvs, vvs, CLASS_NAMES, FEATURES, 0.5, torch.device("cpu"),
                save_dir=tdir / "run1", local_epochs=1, batch_size=16, seed=42, verbose=False,
            )
            res2 = run_independent_clients_experiment(
                MODEL_CFG, tvs, vvs, CLASS_NAMES, FEATURES, 0.5, torch.device("cpu"),
                save_dir=tdir / "run2", local_epochs=1, batch_size=16, seed=42, verbose=False,
            )

            self.assertTrue(res1["all_init_hashes_identical"])
            self.assertTrue(res1["all_weights_changed"])
            self.assertEqual(res1["unique_final_hashes"], 2)
            self.assertTrue(res1["compatibility"]["all_compatible"])

            # Deterministic repeat check
            self.assertEqual(res1["global_init_hash"], res2["global_init_hash"])
            for cid in range(2):
                self.assertEqual(res1["clients"][cid]["final_weight_hash"], res2["clients"][cid]["final_weight_hash"])

            # Missing classes accurately reported and never crash
            self.assertEqual(len(res1["clients"][0]["missing_train_classes"]), 5)
            self.assertIn("Bot", res1["clients"][0]["missing_train_classes"])
            self.assertIn("Bot", res1["clients"][1]["zero_support_val_classes"])
            self.assertIsInstance(tvs[0]._X_mmap, np.memmap)

            # Release Windows mmap handles before TemporaryDirectory cleanup
            for view in tvs + vvs:
                if hasattr(view._X_mmap, "_mmap") and view._X_mmap._mmap is not None:
                    view._X_mmap._mmap.close()
                if hasattr(view._y_all, "_mmap") and view._y_all._mmap is not None:
                    view._y_all._mmap.close()
            del tvs, vvs

    def test_compatibility_checker_catches_mismatch(self) -> None:
        set_deterministic_seed(1)
        m = build_model_from_config(MODEL_CFG)
        init = clone_state_dict_cpu(m.state_dict())
        bad = clone_state_dict_cpu(init)
        bad["classifier.bias"] = torch.zeros(3)
        rep = check_model_compatibility(init, [bad], expected_num_classes=7)
        self.assertFalse(rep["all_compatible"])
        self.assertTrue(len(rep["issues"]) > 0)


class TestPhase5Artifacts(unittest.TestCase):
    def _validate_run_json(self, prefix: str, expected_source: str) -> None:
        metrics_path = REPORTS_DIR / f"{prefix}_client_metrics.json"
        self.assertTrue(metrics_path.exists(), f"Missing {metrics_path}")
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(data["dataset_source"], expected_source)
        self.assertEqual(data["num_clients"], 5)
        self.assertTrue(data["all_init_hashes_identical"])
        self.assertTrue(data["all_weights_changed"])
        self.assertEqual(data["unique_final_hashes"], 5)
        self.assertTrue(data["compatibility"]["all_compatible"])

        # Check every saved checkpoint reloads cleanly with matching final hash & 7 logits
        init_model, init_ckpt = load_checkpoint(ROOT / data["init_checkpoint_path"], device="cpu")
        init_hash = state_dict_sha256(init_model.state_dict())
        self.assertEqual(init_hash, data["global_init_hash"])

        for c in data["clients"]:
            self.assertEqual(c["initial_weight_hash"], data["global_init_hash"])
            c_model, c_ckpt = load_checkpoint(ROOT / c["checkpoint_path"], device="cpu")
            self.assertEqual(state_dict_sha256(c_model.state_dict()), c["final_weight_hash"])
            self.assertEqual(c_ckpt["extra"]["client_id"], c["client_id"])
            with torch.no_grad():
                out = c_model(torch.zeros(2, 69))
            self.assertEqual(tuple(out.shape), (2, 7))
            self.assertTrue(torch.isfinite(out).all())

        self.assertTrue((REPORTS_DIR / f"{prefix}_client_training_report.md").exists())
        self.assertTrue((REPORTS_DIR / f"{prefix}_model_compatibility.json").exists())
        self.assertTrue((REPORTS_DIR / f"{prefix}_resource_usage.json").exists())
        self.assertTrue((REPORTS_DIR / f"{prefix}_client_class_distribution.png").exists())
        self.assertTrue((REPORTS_DIR / f"{prefix}_client_training_curves.png").exists())

    def test_dev100k_artifacts_valid(self) -> None:
        self._validate_run_json("phase5_dev100k", "dev_100k")

    def test_full_alpha_05_artifacts_valid(self) -> None:
        self._validate_run_json("phase5", "full")


if __name__ == "__main__":
    unittest.main(verbosity=2)
