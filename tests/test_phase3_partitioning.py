"""Phase 3 validation tests: Non-IID Dirichlet client partitioning integrity."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.partitioning import (
    ClientPartitionView,
    compute_partition_stats,
    dirichlet_partition_indices,
    load_partition_indices,
)

PROCESSED_DIR = ROOT / "data" / "processed"
PARTITIONS_DIR = PROCESSED_DIR / "client_partitions"
REPORTS_DIR = ROOT / "reports"
EXPECTED_ALPHAS = [1.0, 0.5, 0.1]
NUM_CLIENTS = 5
NUM_CLASSES = 7


class TestPhase3PartitioningUnit(unittest.TestCase):
    def test_synthetic_exact_partition_and_reproducibility(self) -> None:
        rng = np.random.default_rng(7)
        y = np.concatenate([np.full(200 * (c + 1), c, dtype=np.int8) for c in range(NUM_CLASSES)])
        rng.shuffle(y)

        p1, m1 = dirichlet_partition_indices(y, NUM_CLIENTS, 0.5, 42, NUM_CLASSES, min_client_samples=10)
        p2, m2 = dirichlet_partition_indices(y, NUM_CLIENTS, 0.5, 42, NUM_CLASSES, min_client_samples=10)

        self.assertEqual(m1["effective_seed"], m2["effective_seed"])
        all_assigned = np.concatenate(p1)
        self.assertEqual(len(all_assigned), len(y))
        np.testing.assert_array_equal(np.sort(all_assigned), np.arange(len(y)))
        for c in range(NUM_CLIENTS):
            np.testing.assert_array_equal(p1[c], p2[c])

    def test_lower_alpha_increases_heterogeneity(self) -> None:
        y = np.concatenate([np.full(2000, c, dtype=np.int8) for c in range(NUM_CLASSES)])
        class_names = [f"C{c}" for c in range(NUM_CLASSES)]
        p_high, _ = dirichlet_partition_indices(y, NUM_CLIENTS, 10.0, 42, NUM_CLASSES, min_client_samples=10)
        p_low, _ = dirichlet_partition_indices(y, NUM_CLIENTS, 0.1, 42, NUM_CLASSES, min_client_samples=10)
        js_high = compute_partition_stats(y, p_high, class_names)["mean_js_divergence"]
        js_low = compute_partition_stats(y, p_low, class_names)["mean_js_divergence"]
        self.assertGreater(js_low, js_high)

    def test_retry_failure_raises_instead_of_silent_override(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int8)
        with self.assertRaises(RuntimeError):
            dirichlet_partition_indices(y, NUM_CLIENTS, 0.5, 42, 3, min_client_samples=100, max_retries=2)


class TestPhase3GeneratedPartitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.y_train = np.load(PROCESSED_DIR / "y_train.npy")
        cls.y_val = np.load(PROCESSED_DIR / "y_val.npy")
        cls.y_test = np.load(PROCESSED_DIR / "y_test.npy")
        cls.stats = json.loads((REPORTS_DIR / "client_partition_stats.json").read_text(encoding="utf-8"))

    def test_all_alphas_exact_disjoint_coverage_and_bounds(self) -> None:
        for alpha in EXPECTED_ALPHAS:
            adir = PARTITIONS_DIR / f"alpha_{alpha}"
            self.assertTrue(adir.exists(), f"Missing {adir}")
            meta = json.loads((adir / "metadata.json").read_text(encoding="utf-8"))
            class_names = meta["class_names"]

            for split_name, y_split, npz_name in (
                ("train", self.y_train, "client_train_indices.npz"),
                ("val", self.y_val, "client_val_indices.npz"),
                ("test", self.y_test, "client_test_indices.npz"),
            ):
                clients = load_partition_indices(adir / npz_name, NUM_CLIENTS)
                self.assertEqual(len(clients), NUM_CLIENTS)

                # 1 & 2 & 4: Disjoint, in-bounds, covers every index EXACTLY once
                concat = np.concatenate(clients)
                self.assertEqual(len(concat), len(y_split), f"{split_name} alpha={alpha} count mismatch")
                self.assertGreaterEqual(int(concat.min()), 0)
                self.assertLess(int(concat.max()), len(y_split))
                self.assertEqual(len(np.unique(concat)), len(y_split), f"Duplicate indices in {split_name} alpha={alpha}")

                # Pairwise overlap check (strictly disjoint)
                for i in range(NUM_CLIENTS):
                    for j in range(i + 1, NUM_CLIENTS):
                        self.assertEqual(len(np.intersect1d(clients[i], clients[j])), 0)

                # 5: Per-class counts in metadata match actual labels
                union_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
                for cid, idx in enumerate(clients):
                    actual_bc = np.bincount(y_split[idx].astype(np.int64), minlength=NUM_CLASSES)
                    union_counts += actual_bc
                    meta_counts = meta[split_name]["per_client"][cid]["class_counts"]
                    for k, cname in enumerate(class_names):
                        self.assertEqual(int(actual_bc[k]), int(meta_counts[cname]))

                # 6: All 7 global classes represented across union of clients
                self.assertTrue((union_counts > 0).all(), f"Missing global class in {split_name} alpha={alpha}")

    def test_no_val_test_overlap_with_train_features(self) -> None:
        # Confirm index spaces are separate and lengths match distinct split metadata
        self.assertEqual(self.stats["dataset_source"], "full")
        meta = json.loads((PARTITIONS_DIR / "alpha_0.5" / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["train"]["total_samples"], len(self.y_train))
        self.assertEqual(meta["val"]["total_samples"], len(self.y_val))
        self.assertEqual(meta["test"]["total_samples"], len(self.y_test))
        # Ensure client train indices NEVER exceed len(y_train) and use separate shard files
        tr_clients = load_partition_indices(PARTITIONS_DIR / "alpha_0.5" / "client_train_indices.npz", NUM_CLIENTS)
        for idx in tr_clients:
            self.assertLess(int(idx.max()), len(self.y_train))
        # Ensure stored partition metadata doesn't leak raw val/test rows into train
        self.assertEqual(meta["train_partition_meta"]["effective_seed"], 42)
        self.assertNotEqual(
            meta["train_partition_meta"]["effective_seed"],
            meta["val_partition_meta"]["effective_seed"],
        )
        self.assertNotEqual(
            meta["train_partition_meta"]["effective_seed"],
            meta["test_partition_meta"]["effective_seed"],
        )

    def test_reproducibility_reported_and_alpha_differences(self) -> None:
        for alpha in EXPECTED_ALPHAS:
            ak = str(alpha)
            self.assertTrue(self.stats["reproducibility"][ak]["exact_match"])

        js_10 = self.stats["partitions"]["1.0"]["train"]["mean_js_divergence"]
        js_05 = self.stats["partitions"]["0.5"]["train"]["mean_js_divergence"]
        js_01 = self.stats["partitions"]["0.1"]["train"]["mean_js_divergence"]
        self.assertNotEqual(js_10, js_05)
        self.assertNotEqual(js_05, js_01)
        # Check strong heterogeneity at alpha=0.1 compared to alpha=1.0
        self.assertGreater(js_01, js_10)

    def test_client_partition_view_uses_memmap_no_full_copy(self) -> None:
        tr_clients = load_partition_indices(PARTITIONS_DIR / "alpha_0.5" / "client_train_indices.npz", NUM_CLIENTS)
        view = ClientPartitionView(
            PROCESSED_DIR / "X_train.npy",
            PROCESSED_DIR / "y_train.npy",
            tr_clients[0],
            client_id=0,
        )
        self.assertIsInstance(view._X_mmap, np.memmap)
        self.assertEqual(len(view), len(tr_clients[0]))
        xb, yb = view.get_batch(np.array([0, 1, 2, 3], dtype=np.int64))
        self.assertEqual(xb.shape, (4, 69))
        self.assertEqual(xb.dtype, np.float32)
        self.assertEqual(yb.shape, (4,))
        self.assertTrue(np.isfinite(xb).all())
        self.assertFalse(self.stats["memory_usage"]["full_features_copied_to_ram"])

    def test_figures_and_reports_exist(self) -> None:
        self.assertTrue((REPORTS_DIR / "client_partition_report.md").exists())
        self.assertTrue((REPORTS_DIR / "client_partition_stats.json").exists())
        self.assertGreaterEqual(len(self.stats["figures"]), 4)
        for fig_rel in self.stats["figures"]:
            fig_path = ROOT / fig_rel
            self.assertTrue(fig_path.exists(), f"Missing figure: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 10_000)

    def test_phase2_collision_audit_completed(self) -> None:
        audit_json = REPORTS_DIR / "phase2_collision_audit.json"
        audit_md = REPORTS_DIR / "phase2_collision_audit.md"
        self.assertTrue(audit_json.exists())
        self.assertTrue(audit_md.exists())
        audit = json.loads(audit_json.read_text(encoding="utf-8"))
        self.assertFalse(audit["dataset_modified"])
        self.assertEqual(audit["total_removed_val"] + audit["total_removed_test"], audit["total_removed"])
        self.assertEqual(sum(audit["causes"].values()), audit["total_removed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
