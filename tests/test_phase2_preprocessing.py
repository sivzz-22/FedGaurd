"""Phase 2 validation tests: unit tests + integration checks on processed artifacts."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (
    OrderedLabelEncoder,
    _deduplicate_indices,
    clean_feature_chunk,
    hash_float32_matrix,
    map_label_to_class,
    normalize_raw_label,
    transform_inference_df,
)

PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = PROCESSED_DIR / "artifacts"
SUBSETS_DIR = PROCESSED_DIR / "subsets"
REPORTS_DIR = ROOT / "reports"


class TestPhase2Unit(unittest.TestCase):
    def test_label_normalization_and_mapping(self) -> None:
        mapping = {
            "BENIGN": "BENIGN",
            "FTP-Patator": "BruteForce",
            "SSH-Patator": "BruteForce",
            "Web Attack Brute Force": "WebAttack",
            "Web Attack XSS": "WebAttack",
        }
        excluded = {"Infiltration", "Heartbleed", "Web Attack Sql Injection"}

        self.assertEqual(normalize_raw_label("  Web Attack \ufffd Brute Force  "), "Web Attack Brute Force")
        self.assertEqual(normalize_raw_label("Web Attack \u2013 XSS"), "Web Attack XSS")
        self.assertEqual(normalize_raw_label("Web Attack - Sql Injection"), "Web Attack Sql Injection")
        self.assertEqual(normalize_raw_label("FTP-Patator"), "FTP-Patator")

        self.assertEqual(map_label_to_class("Web Attack \ufffd Brute Force", mapping, excluded)[0], "WebAttack")
        self.assertEqual(map_label_to_class("Web Attack \ufffd XSS", mapping, excluded)[0], "WebAttack")
        self.assertIsNone(map_label_to_class("Web Attack \ufffd Sql Injection", mapping, excluded)[0])
        self.assertIsNone(map_label_to_class("Heartbleed", mapping, excluded)[0])
        self.assertEqual(map_label_to_class("FTP-Patator", mapping, excluded)[0], "BruteForce")

        with self.assertRaises(ValueError):
            map_label_to_class("Unknown Attack XYZ", mapping, excluded)

    def test_ordered_label_encoder(self) -> None:
        classes = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
        enc = OrderedLabelEncoder(classes)
        ids = enc.transform(["Bot", "BENIGN", "WebAttack", "DDoS"])
        np.testing.assert_array_equal(ids, np.array([6, 0, 5, 1], dtype=np.int8))
        self.assertEqual(list(enc.inverse_transform(ids)), ["Bot", "BENIGN", "WebAttack", "DDoS"])
        with self.assertRaises(ValueError):
            enc.inverse_transform([99])

    def test_feature_specific_cleaning_rules(self) -> None:
        df = pd.DataFrame(
            {
                "Flow Duration": [100.0, -5.0, np.inf, 0.0],
                "Flow IAT Min": [1.0, -14.0, -np.inf, 5.0],
                "Fwd Header Length": [20.0, -32212234632.0, np.nan, 40.0],
                "Init_Win_bytes_forward": [8192.0, -1.0, -2.0, 29200.0],
                "Init_Win_bytes_backward": [-1.0, 256.0, np.nan, -1.0],
            }
        )
        cols = list(df.columns)
        non_neg = {"Flow Duration", "Flow IAT Min", "Fwd Header Length"}
        sent_neg1 = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}

        cleaned = clean_feature_chunk(df, cols, non_neg, sent_neg1)
        self.assertEqual(cleaned.dtype, np.float32)

        # Invalid negatives and infs became NaN
        self.assertTrue(np.isnan(cleaned[1, 0]))
        self.assertTrue(np.isnan(cleaned[2, 0]))
        self.assertTrue(np.isnan(cleaned[1, 1]))
        self.assertTrue(np.isnan(cleaned[2, 1]))
        self.assertTrue(np.isnan(cleaned[1, 2]))

        # -1 sentinel MUST be preserved; < -1 becomes NaN
        self.assertEqual(cleaned[1, 3], -1.0)
        self.assertTrue(np.isnan(cleaned[2, 3]))
        self.assertEqual(cleaned[0, 4], -1.0)
        self.assertEqual(cleaned[3, 4], -1.0)

    def test_deduplication_drops_same_label_dups_and_conflicts(self) -> None:
        X = np.array(
            [
                [1.0, 2.0],  # unique, class 0
                [3.0, 4.0],  # dup same label (class 1) -> keep 1
                [3.0, 4.0],  # dup same label (class 1) -> drop
                [5.0, 6.0],  # conflict (class 0 vs 2) -> drop all
                [5.0, 6.0],  # conflict -> drop all
                [7.0, np.nan],  # unique with NaN, class 3
                [7.0, np.nan],  # dup with NaN same label -> drop
            ],
            dtype=np.float32,
        )
        y = np.array([0, 1, 1, 0, 2, 3, 3], dtype=np.int8)
        hashes = hash_float32_matrix(X)
        keep_idx, stats = _deduplicate_indices(hashes, y)
        np.testing.assert_array_equal(keep_idx, np.array([0, 1, 5], dtype=np.int64))
        self.assertEqual(stats["same_label_duplicates_dropped"], 2)
        self.assertEqual(stats["conflicting_feature_groups"], 1)
        self.assertEqual(stats["conflicting_rows_dropped"], 2)
        self.assertEqual(stats["kept_rows"], 3)


class TestPhase2ProcessedArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.feature_cfg = json.loads((ARTIFACTS_DIR / "feature_config.json").read_text(encoding="utf-8"))
        cls.feature_list = json.loads((ARTIFACTS_DIR / "feature_list.json").read_text(encoding="utf-8"))
        cls.label_map = json.loads((ARTIFACTS_DIR / "label_mapping.json").read_text(encoding="utf-8"))
        cls.split_meta = json.loads((ARTIFACTS_DIR / "split_metadata.json").read_text(encoding="utf-8"))
        cls.mem_report = json.loads((REPORTS_DIR / "memory_usage_report.json").read_text(encoding="utf-8"))
        cls.imputer = joblib.load(ARTIFACTS_DIR / "imputer.joblib")
        cls.scaler = joblib.load(ARTIFACTS_DIR / "scaler.joblib")
        cls.encoder = joblib.load(ARTIFACTS_DIR / "label_encoder.joblib")

    def test_feature_order_and_ablation_config(self) -> None:
        self.assertEqual(self.feature_list, self.feature_cfg["feature_columns"])
        self.assertEqual(len(self.feature_list), self.feature_cfg["num_features"])
        self.assertIn("Destination Port", self.feature_list)
        self.assertNotIn("Destination Port", self.feature_cfg["ablation_feature_columns_no_dest_port"])
        self.assertNotIn("Fwd Header Length.1", self.feature_list)
        self.assertNotIn("Label", self.feature_list)
        for const_col in self.feature_cfg["dropped_columns"]["constant_columns"]:
            self.assertNotIn(const_col, self.feature_list)
        self.assertEqual(self.feature_cfg["fwd_header_length_duplicate_check"]["mismatches"], 0)

    def test_label_ids_and_class_coverage(self) -> None:
        expected_classes = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
        self.assertEqual(self.label_map["final_classes"], expected_classes)
        self.assertEqual(list(self.encoder.classes_), expected_classes)

        for split in ("train", "val", "test"):
            y = np.load(PROCESSED_DIR / f"y_{split}.npy")
            self.assertEqual(y.dtype, np.int8)
            self.assertEqual(len(y), self.split_meta["sizes"][split])
            self.assertEqual(set(np.unique(y).tolist()), set(range(len(expected_classes))))

        class_dist = json.loads((REPORTS_DIR / "class_distribution.json").read_text(encoding="utf-8"))
        for cls_name, cnt in class_dist["post_dedup_total"].items():
            self.assertGreaterEqual(cnt, 500, f"Class {cls_name} below threshold: {cnt}")

    def test_memmap_no_nan_inf_and_train_only_scaling(self) -> None:
        chunk_size = 50_000
        for split in ("train", "val", "test"):
            X = np.load(PROCESSED_DIR / f"X_{split}.npy", mmap_mode="r")
            self.assertIsInstance(X, np.memmap)
            self.assertEqual(X.dtype, np.float32)
            self.assertEqual(X.shape, (self.split_meta["sizes"][split], self.feature_cfg["num_features"]))
            for start in range(0, X.shape[0], chunk_size):
                chunk = X[start : start + chunk_size]
                self.assertTrue(np.isfinite(chunk).all(), f"Non-finite values found in {split} rows {start}+")

        # Verify imputer and scaler sample counts match train size ONLY
        train_n = self.split_meta["sizes"]["train"]
        self.assertEqual(self.split_meta["imputer_n_samples_fit"], train_n)
        self.assertEqual(self.split_meta["scaler_n_samples_seen"], train_n)
        self.assertEqual(self.imputer.n_features_in_, self.feature_cfg["num_features"])
        self.assertEqual(self.scaler.n_features_in_, self.feature_cfg["num_features"])

        # Verify train split mean ~ 0 and std ~ 1 on non-zero-var features (computed chunked)
        X_tr = np.load(PROCESSED_DIR / "X_train.npy", mmap_mode="r")
        s1 = np.zeros(X_tr.shape[1], dtype=np.float64)
        s2 = np.zeros(X_tr.shape[1], dtype=np.float64)
        n = 0
        for start in range(0, X_tr.shape[0], chunk_size):
            c = X_tr[start : start + chunk_size].astype(np.float64)
            s1 += c.sum(axis=0)
            s2 += (c * c).sum(axis=0)
            n += len(c)
        mean = s1 / n
        std = np.sqrt(np.maximum(0.0, s2 / n - mean * mean))
        np.testing.assert_allclose(mean, 0.0, atol=1e-2)
        non_const = self.scaler.var_ > 0.0
        np.testing.assert_allclose(std[non_const], 1.0, atol=1e-2)

    def test_no_exact_duplicates_cross_splits(self) -> None:
        chunk_size = 50_000

        def _collect_hashes(split: str) -> np.ndarray:
            X = np.load(PROCESSED_DIR / f"X_{split}.npy", mmap_mode="r")
            parts = []
            for start in range(0, X.shape[0], chunk_size):
                parts.append(hash_float32_matrix(X[start : start + chunk_size]))
            return np.unique(np.concatenate(parts))

        h_tr = _collect_hashes("train")
        h_va = _collect_hashes("val")
        h_te = _collect_hashes("test")

        self.assertEqual(len(np.intersect1d(h_tr, h_va)), 0, "Duplicate leakage between train and val!")
        self.assertEqual(len(np.intersect1d(h_tr, h_te)), 0, "Duplicate leakage between train and test!")
        self.assertEqual(len(np.intersect1d(h_va, h_te)), 0, "Duplicate leakage between val and test!")

    def test_dev_subsets_valid_and_no_nan_inf(self) -> None:
        for subset_name in ("dev_100k", "dev_300k"):
            sdir = SUBSETS_DIR / subset_name
            meta = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["class_counts_total"]), 7)
            for split in ("train", "val", "test"):
                X = np.load(sdir / f"X_{split}.npy", mmap_mode="r")
                y = np.load(sdir / f"y_{split}.npy")
                self.assertEqual(X.shape[0], len(y))
                self.assertEqual(X.shape[1], self.feature_cfg["num_features"])
                self.assertEqual(X.dtype, np.float32)
                self.assertEqual(y.dtype, np.int8)
                self.assertTrue(np.isfinite(X).all())
                self.assertEqual(set(np.unique(y).tolist()), set(range(7)))

    def test_inference_transform_helper(self) -> None:
        # Build a tiny fake CSV frame with exact required columns + Label column + whitespace
        data = {f" {c} ": [0.0, 1.0, -5.0] for c in self.feature_list}
        data[" Label "] = ["BENIGN", "DDoS", "Bot"]
        df = pd.DataFrame(data)
        X_scaled, info = transform_inference_df(df, ARTIFACTS_DIR)
        self.assertEqual(X_scaled.shape, (3, len(self.feature_list)))
        self.assertEqual(X_scaled.dtype, np.float32)
        self.assertTrue(info["had_label_column_removed"])
        self.assertTrue(np.isfinite(X_scaled).all())

        # Missing required feature must fail loudly
        bad_df = df.drop(columns=[f" {self.feature_list[0]} "])
        with self.assertRaises(ValueError):
            transform_inference_df(bad_df, ARTIFACTS_DIR)

    def test_memory_report_reasonable(self) -> None:
        self.assertIn("peak_process_rss_mb", self.mem_report)
        self.assertLess(self.mem_report["peak_process_rss_mb"], 4096.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
