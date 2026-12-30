"""Phase 6 unit and integration tests for standard FedAvg baseline."""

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

from src.federated.fedavg import aggregate_fedavg, compute_sample_weights, run_fedavg_experiment
from src.models.cnn1d import load_checkpoint
from src.partitioning import ClientPartitionView
from src.training.client_trainer import clone_state_dict_cpu, state_dict_sha256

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


class TestPhase6FedAvgUnit(unittest.TestCase):
    def test_manual_equal_and_unequal_weighted_aggregation(self) -> None:
        s0 = {
            "w": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
            "bn.running_mean": torch.tensor([10.0, 20.0], dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(5, dtype=torch.int64),
        }
        s1 = {
            "w": torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32),
            "bn.running_mean": torch.tensor([30.0, 60.0], dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(12, dtype=torch.int64),
        }
        h0_before = state_dict_sha256(s0)
        h1_before = state_dict_sha256(s1)

        # Equal weights (50 / 50)
        eq_state, eq_meta = aggregate_fedavg([s0, s1], [100, 100])
        torch.testing.assert_close(eq_state["w"], torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
        torch.testing.assert_close(eq_state["bn.running_mean"], torch.tensor([20.0, 40.0]))
        self.assertEqual(int(eq_state["bn.num_batches_tracked"].item()), 12)
        self.assertEqual(eq_state["bn.num_batches_tracked"].dtype, torch.int64)
        self.assertAlmostEqual(eq_meta["weight_sum"], 1.0, places=10)

        # Unequal weights (25% / 75%)
        un_state, un_meta = aggregate_fedavg([s0, s1], [10, 30])
        torch.testing.assert_close(un_state["w"], torch.tensor([[4.0, 5.0], [6.0, 7.0]]))
        torch.testing.assert_close(un_state["bn.running_mean"], torch.tensor([25.0, 50.0]))
        self.assertEqual(int(un_state["bn.num_batches_tracked"].item()), 12)
        np.testing.assert_allclose(un_meta["weights"], [0.25, 0.75], atol=1e-10)

        # Source client state_dicts MUST NOT be mutated
        self.assertEqual(state_dict_sha256(s0), h0_before)
        self.assertEqual(state_dict_sha256(s1), h1_before)

    def test_validation_rejects_bad_inputs(self) -> None:
        s0 = {"w": torch.tensor([1.0, 2.0])}
        s_nan = {"w": torch.tensor([1.0, float("nan")])}
        s_shape = {"w": torch.tensor([1.0, 2.0, 3.0])}
        with self.assertRaises(ValueError):
            aggregate_fedavg([s0, s_nan], [10, 10])
        with self.assertRaises(ValueError):
            aggregate_fedavg([s0, s_shape], [10, 10])
        with self.assertRaises(ValueError):
            compute_sample_weights([0, 0])
        with self.assertRaises(ValueError):
            compute_sample_weights([-1, 5])

    def test_deterministic_aggregation(self) -> None:
        s0 = {"w": torch.tensor([1.23, -4.56]), "b": torch.tensor(3, dtype=torch.int64)}
        s1 = {"w": torch.tensor([-7.89, 0.12]), "b": torch.tensor(8, dtype=torch.int64)}
        a1, _ = aggregate_fedavg([s0, s1], [37, 63])
        a2, _ = aggregate_fedavg([s0, s1], [37, 63])
        self.assertEqual(state_dict_sha256(a1), state_dict_sha256(a2))

    def test_multi_round_reset_and_independence(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            X_tr = rng.normal(size=(120, 69)).astype(np.float32)
            y_tr = rng.integers(0, 7, size=(120,), dtype=np.int8)
            X_va = rng.normal(size=(40, 69)).astype(np.float32)
            y_va = rng.integers(0, 7, size=(40,), dtype=np.int8)
            np.save(tdir / "X_tr.npy", X_tr)
            np.save(tdir / "y_tr.npy", y_tr)
            np.save(tdir / "X_va.npy", X_va)
            np.save(tdir / "y_va.npy", y_va)

            tvs = [
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", np.arange(0, 40), 0),
                ClientPartitionView(tdir / "X_tr.npy", tdir / "y_tr.npy", np.arange(40, 120), 1),
            ]
            vvs = [
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", np.arange(0, 20), 0),
                ClientPartitionView(tdir / "X_va.npy", tdir / "y_va.npy", np.arange(20, 40), 1),
            ]
            res = run_fedavg_experiment(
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
            self.assertTrue(res["integrity"]["all_rounds_weights_changed"])
            self.assertTrue(res["integrity"]["all_rounds_client_states_unmutated"])
            # Round 2 MUST start from Round 1's aggregated global model hash
            self.assertEqual(
                res["rounds"][1]["global_hash_before"],
                res["rounds"][0]["global_hash_after"],
            )
            # Sample weights match exact unequal client sizes (40 / 120 vs 80 / 120)
            np.testing.assert_allclose(res["rounds"][0]["aggregation"]["weights"], [1 / 3, 2 / 3], atol=1e-6)
            # Reload best checkpoint cleanly
            bm, _ = load_checkpoint(res["best_checkpoint_path"], device="cpu")
            with torch.no_grad():
                out = bm(torch.zeros(3, 69))
            self.assertEqual(tuple(out.shape), (3, 7))
            self.assertTrue(torch.isfinite(out).all())

            for v in tvs + vvs:
                if hasattr(v._X_mmap, "_mmap") and v._X_mmap._mmap is not None:
                    v._X_mmap._mmap.close()
                if hasattr(v._y_all, "_mmap") and v._y_all._mmap is not None:
                    v._y_all._mmap.close()
            del tvs, vvs


class TestPhase6Artifacts(unittest.TestCase):
    def _validate(self, prefix: str, expected_source: str) -> None:
        mpath = REPORTS_DIR / f"{prefix}_fedavg_metrics.json"
        self.assertTrue(mpath.exists(), f"Missing {mpath}")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(data["algorithm"], "fedavg")
        self.assertEqual(data["dataset_source"], expected_source)
        self.assertEqual(data["num_clients"], 5)
        self.assertEqual(data["num_rounds"], 5)
        self.assertTrue(data["integrity"]["all_rounds_init_verified"])
        self.assertTrue(data["integrity"]["all_rounds_weights_changed"])
        self.assertTrue(data["integrity"]["all_rounds_client_states_unmutated"])
        self.assertTrue(data["integrity"]["all_weights_sum_to_one"])

        # Round-to-round chaining check
        for i in range(1, len(data["rounds"])):
            self.assertEqual(
                data["rounds"][i]["global_hash_before"],
                data["rounds"][i - 1]["global_hash_after"],
            )

        bm, ckpt = load_checkpoint(ROOT / data["best_checkpoint_path"], device="cpu")
        self.assertEqual(ckpt["extra"]["algorithm"], "fedavg")
        with torch.no_grad():
            out = bm(torch.zeros(4, 69))
        self.assertEqual(tuple(out.shape), (4, 7))
        self.assertTrue(torch.isfinite(out).all())

        for suffix in (
            "fedavg_report.md",
            "round_metrics.png",
            "confusion_matrix.png",
            "per_class_comparison.png",
            "resource_usage.json",
            "aggregation_integrity.json",
        ):
            self.assertTrue((REPORTS_DIR / f"{prefix}_{suffix}").exists(), f"Missing {prefix}_{suffix}")

    def test_dev100k_fedavg_artifacts(self) -> None:
        self._validate("phase6_dev100k", "dev_100k")

    def test_full_alpha_05_fedavg_artifacts(self) -> None:
        self._validate("phase6", "full")


if __name__ == "__main__":
    unittest.main(verbosity=2)
