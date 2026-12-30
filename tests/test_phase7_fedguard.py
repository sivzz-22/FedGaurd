"""Phase 7 unit and integration tests for FedGuard class-aware aggregation."""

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

from src.federated.fedguard import (
    aggregate_fedguard,
    compute_class_aware_weights,
    run_fedguard_experiment,
)
from src.models.cnn1d import load_checkpoint
from src.partitioning import ClientPartitionView
from src.training.client_trainer import state_dict_sha256

REPORTS_DIR = ROOT / "reports"
CLASS_NAMES = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
FEATURES = [f"f_{i}" for i in range(69)]
SMALL_MODEL_CFG = {
    "num_features": 69,
    "num_classes": 7,
    "conv_channels": [8, 16],
    "kernel_size": 3,
    "adaptive_pool_output_size": 2,
    "fc_hidden_dim": 12,
    "dropout": 0.1,
}


class TestPhase7FedGuardUnit(unittest.TestCase):
    def test_manual_class_aware_aggregation_all_rules(self) -> None:
        # 3 clients, 4 classes (class 2 has ZERO support across all clients!)
        # Client 0: 100 samples (class0=90, class1=10, class2=0, class3=0)
        # Client 1: 100 samples (class0=10, class1=10, class2=0, class3=80)
        # Client 2:  50 samples (class0=0,  class1=30, class2=0, class3=20)
        # Shared weights p_k = [0.4, 0.4, 0.2]
        # Class 0 eligible [0,1]: [0.9, 0.1, 0.0]
        # Class 1 eligible [0,1,2]: [0.2, 0.2, 0.6]
        # Class 2 eligible []: retain previous global verbatim!
        # Class 3 eligible [1,2]: [0.0, 0.8, 0.2]
        prev = {
            "feature_extractor.w": torch.tensor([0.0, 0.0]),
            "feature_extractor.bn.running_mean": torch.tensor([0.0, 0.0]),
            "feature_extractor.bn.num_batches_tracked": torch.tensor(1, dtype=torch.int64),
            "classifier.weight": torch.tensor(
                [[9.0, 9.0], [9.0, 9.0], [42.0, -42.0], [9.0, 9.0]], dtype=torch.float32
            ),
            "classifier.bias": torch.tensor([9.0, 9.0, 7.5, 9.0], dtype=torch.float32),
        }
        c0 = {
            "feature_extractor.w": torch.tensor([10.0, 0.0]),
            "feature_extractor.bn.running_mean": torch.tensor([2.0, 4.0]),
            "feature_extractor.bn.num_batches_tracked": torch.tensor(5, dtype=torch.int64),
            "classifier.weight": torch.tensor(
                [[1.0, 1.0], [10.0, 0.0], [999.0, 999.0], [1000.0, 1000.0]], dtype=torch.float32
            ),
            "classifier.bias": torch.tensor([1.0, 10.0, 999.0, 1000.0], dtype=torch.float32),
        }
        c1 = {
            "feature_extractor.w": torch.tensor([20.0, 5.0]),
            "feature_extractor.bn.running_mean": torch.tensor([6.0, 8.0]),
            "feature_extractor.bn.num_batches_tracked": torch.tensor(11, dtype=torch.int64),
            "classifier.weight": torch.tensor(
                [[11.0, 11.0], [20.0, 5.0], [-888.0, -888.0], [2.0, 4.0]], dtype=torch.float32
            ),
            "classifier.bias": torch.tensor([11.0, 20.0, -888.0, 2.0], dtype=torch.float32),
        }
        c2 = {
            "feature_extractor.w": torch.tensor([50.0, 10.0]),
            "feature_extractor.bn.running_mean": torch.tensor([10.0, 12.0]),
            "feature_extractor.bn.num_batches_tracked": torch.tensor(4, dtype=torch.int64),
            "classifier.weight": torch.tensor(
                [[5000.0, 5000.0], [0.0, 10.0], [777.0, 777.0], [12.0, 14.0]], dtype=torch.float32
            ),
            "classifier.bias": torch.tensor([5000.0, 0.0, 777.0, 12.0], dtype=torch.float32),
        }

        h_prev = state_dict_sha256(prev)
        h_c = [state_dict_sha256(s) for s in (c0, c1, c2)]

        class_counts = np.array(
            [
                [90, 10, 0, 0],
                [10, 10, 0, 80],
                [0, 30, 0, 20],
            ],
            dtype=np.int64,
        )
        agg, meta = aggregate_fedguard(
            prev, [c0, c1, c2], [100, 100, 50], class_counts, class_names=["C0", "C1", "C2", "C3"]
        )

        # 1. Shared extractor uses FedAvg p_k = [0.4, 0.4, 0.2]
        # [0.4*10 + 0.4*20 + 0.2*50, 0.4*0 + 0.4*5 + 0.2*10] = [22.0, 4.0]
        torch.testing.assert_close(agg["feature_extractor.w"], torch.tensor([22.0, 4.0]))
        # 11. BatchNorm float buffer weighted by p_k: [0.4*2+0.4*6+0.2*10, 0.4*4+0.4*8+0.2*12] = [5.2, 7.2]
        torch.testing.assert_close(agg["feature_extractor.bn.running_mean"], torch.tensor([5.2, 7.2]))
        # 12. BatchNorm int buffer uses max
        self.assertEqual(int(agg["feature_extractor.bn.num_batches_tracked"].item()), 11)
        self.assertEqual(agg["feature_extractor.bn.num_batches_tracked"].dtype, torch.int64)

        # 2,3,4,5,6. Classifier rows & biases use class-specific weights; zero-support excluded & retained
        # Class 0: 0.9*1 + 0.1*11 = 2.0 (client 2's 5000 MUST have zero effect!)
        torch.testing.assert_close(agg["classifier.weight"][0], torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(agg["classifier.bias"][0], torch.tensor(2.0))
        # Class 1: 0.2*[10,0] + 0.2*[20,5] + 0.6*[0,10] = [6.0, 7.0]; bias = 6.0
        torch.testing.assert_close(agg["classifier.weight"][1], torch.tensor([6.0, 7.0]))
        torch.testing.assert_close(agg["classifier.bias"][1], torch.tensor(6.0))
        # Class 2 (zero support): retained EXACTLY from prev
        torch.testing.assert_close(agg["classifier.weight"][2], torch.tensor([42.0, -42.0]))
        torch.testing.assert_close(agg["classifier.bias"][2], torch.tensor(7.5))
        # Class 3: 0.8*[2,4] + 0.2*[12,14] = [4.0, 6.0]; bias = 4.0 (client 0's 1000 MUST have zero effect!)
        torch.testing.assert_close(agg["classifier.weight"][3], torch.tensor([4.0, 6.0]))
        torch.testing.assert_close(agg["classifier.bias"][3], torch.tensor(4.0))

        self.assertEqual(meta["zero_support_class_ids"], [2])
        self.assertEqual(meta["per_class"]["C2"]["retained_previous_global"], True)
        # 8. Source states strictly unmutated
        self.assertEqual(state_dict_sha256(prev), h_prev)
        self.assertEqual([state_dict_sha256(s) for s in (c0, c1, c2)], h_c)

        # 13. Deterministic repeat
        agg2, _ = aggregate_fedguard(
            prev, [c0, c1, c2], [100, 100, 50], class_counts, class_names=["C0", "C1", "C2", "C3"]
        )
        self.assertEqual(state_dict_sha256(agg), state_dict_sha256(agg2))

    def test_equal_class_counts_produce_equal_weights(self) -> None:
        counts = np.array([[25, 0], [25, 10], [25, 10]], dtype=np.int64)
        w, zero = compute_class_aware_weights(counts)
        self.assertEqual(zero, [])
        np.testing.assert_allclose(w[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)
        np.testing.assert_allclose(w[1], [0.0, 0.5, 0.5], atol=1e-12)

    def test_validation_rejects_nan_and_mismatch(self) -> None:
        prev = {
            "classifier.weight": torch.zeros(2, 2),
            "classifier.bias": torch.zeros(2),
        }
        bad = {
            "classifier.weight": torch.tensor([[1.0, float("nan")], [0.0, 0.0]]),
            "classifier.bias": torch.zeros(2),
        }
        with self.assertRaises(ValueError):
            aggregate_fedguard(prev, [bad], [10], np.array([[5, 5]]))
        with self.assertRaises(ValueError):
            aggregate_fedguard(prev, [prev], [10], np.array([[3, 3]]))  # sum 6 != 10

    def test_multi_round_fedguard_chaining_and_checkpoint(self) -> None:
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            X_tr = rng.normal(size=(100, 69)).astype(np.float32)
            # Client 0 lacks classes 5 & 6; Client 1 lacks classes 0 & 1; class 6 has ZERO samples everywhere!
            y_tr = np.array([0] * 20 + [1] * 20 + [2] * 10 + [3] * 20 + [4] * 20 + [5] * 10, dtype=np.int8)
            X_va = rng.normal(size=(40, 69)).astype(np.float32)
            y_va = rng.integers(0, 7, size=(40,), dtype=np.int8)
            np.save(tdir / "X_tr.npy", X_tr)
            np.save(tdir / "y_tr.npy", y_tr)
            np.save(tdir / "X_va.npy", X_va)
            np.save(tdir / "y_va.npy", y_va)

            tvs = [
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", np.arange(0, 50), 0),
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", np.arange(50, 100), 1),
            ]
            vvs = [
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", np.arange(0, 20), 0),
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", np.arange(20, 40), 1),
            ]
            res = run_fedguard_experiment(
                model_cfg=SMALL_MODEL_CFG,
                train_views=tvs,
                val_views=vvs,
                X_global_val=X_va,
                y_global_val=y_va,
                X_global_test=X_va,
                y_global_test=y_va,
                class_names=CLASS_NAMES,
                feature_columns=FEATURES,
                alpha=0.5,
                device=torch.device("cpu"),
                save_dir=tdir / "run",
                num_rounds=2,
                local_epochs=1,
                batch_size=16,
                seed=42,
                verbose=False,
            )

            self.assertTrue(res["integrity"]["all_rounds_init_verified"])
            self.assertTrue(res["integrity"]["all_rounds_client_states_unmutated"])
            self.assertTrue(res["integrity"]["all_class_weights_valid"])
            self.assertEqual(res["rounds"][1]["global_hash_before"], res["rounds"][0]["global_hash_after"])
            # Class 6 (Bot) has zero global support -> MUST retain initial global row!
            self.assertEqual(res["rounds"][0]["aggregation"]["zero_support_class_names"], ["Bot"])
            self.assertTrue(res["rounds"][0]["aggregation"]["per_class"]["Bot"]["retained_previous_global"])
            init_m, _ = load_checkpoint(res["init_checkpoint_path"], device="cpu")
            r1_m, _ = load_checkpoint(res["rounds"][0]["checkpoint_path"], device="cpu")
            torch.testing.assert_close(r1_m.classifier.weight[6], init_m.classifier.weight[6])
            torch.testing.assert_close(r1_m.classifier.bias[6], init_m.classifier.bias[6])

            for v in tvs + vvs:
                if hasattr(v._X_mmap, "_mmap") and v._X_mmap._mmap is not None:
                    v._X_mmap._mmap.close()
                if hasattr(v._y_all, "_mmap") and v._y_all._mmap is not None:
                    v._y_all._mmap.close()
            del tvs, vvs


class TestPhase7Artifacts(unittest.TestCase):
    def _validate(self, prefix: str, expected_source: str, p6_prefix: str) -> None:
        mpath = REPORTS_DIR / f"{prefix}_fedguard_metrics.json"
        self.assertTrue(mpath.exists(), f"Missing {mpath}")
        fg = json.loads(mpath.read_text(encoding="utf-8"))
        fa = json.loads((REPORTS_DIR / f"{p6_prefix}_fedavg_metrics.json").read_text(encoding="utf-8"))

        self.assertEqual(fg["algorithm"], "fedguard_class_aware")
        self.assertEqual(fg["dataset_source"], expected_source)
        # Fair comparison parity: identical initial global model hash with Phase 6!
        self.assertEqual(fg["init_global_hash"], fa["init_global_hash"])
        self.assertTrue(fg["integrity"]["all_rounds_init_verified"])
        self.assertTrue(fg["integrity"]["all_rounds_weights_changed"])
        self.assertTrue(fg["integrity"]["all_rounds_client_states_unmutated"])
        self.assertTrue(fg["integrity"]["all_class_weights_valid"])

        bm, ckpt = load_checkpoint(ROOT / fg["best_checkpoint_path"], device="cpu")
        self.assertEqual(ckpt["extra"]["algorithm"], "fedguard_class_aware")
        with torch.no_grad():
            out = bm(torch.zeros(4, 69))
        self.assertEqual(tuple(out.shape), (4, 7))
        self.assertTrue(torch.isfinite(out).all())

        for suffix in (
            "fedguard_report.md",
            "aggregation_weights.json",
            "aggregation_integrity.json",
            "resource_usage.json",
            "model_comparison.png",
            "per_class_comparison.png",
            "confusion_matrix.png",
        ):
            self.assertTrue((REPORTS_DIR / f"{prefix}_{suffix}").exists(), f"Missing {prefix}_{suffix}")

    def test_dev100k_fedguard_artifacts(self) -> None:
        self._validate("phase7_dev100k", "dev_100k", "phase6_dev100k")

    def test_full_alpha_05_fedguard_artifacts(self) -> None:
        self._validate("phase7", "full", "phase6")


if __name__ == "__main__":
    unittest.main(verbosity=2)
