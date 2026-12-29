"""Phase 4 unit and integration tests for FedGuard 1D CNN and local trainer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import compute_classification_metrics
from src.models.cnn1d import FedGuardCNN1D, load_checkpoint, save_checkpoint
from src.training.local_trainer import evaluate_model_memmap, set_deterministic_seed

REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "data" / "processed" / "artifacts"


class TestPhase4CNNUnit(unittest.TestCase):
    def setUp(self) -> None:
        set_deterministic_seed(42)
        self.model = FedGuardCNN1D(num_features=69, num_classes=7)

    def test_input_output_shapes_and_batch_sizes(self) -> None:
        self.model.eval()
        for bs in (1, 7, 32, 64):
            x2d = torch.randn(bs, 69)
            x3d = x2d.unsqueeze(1)
            with torch.no_grad():
                out2 = self.model(x2d)
                out3 = self.model(x3d)
            self.assertEqual(out2.shape, (bs, 7))
            self.assertEqual(out3.shape, (bs, 7))
            self.assertTrue(torch.isfinite(out2).all())
            self.assertTrue(torch.allclose(out2, out3, atol=1e-6))

        with self.assertRaises(ValueError):
            self.model(torch.randn(4, 10))

    def test_finite_loss_and_backprop_cpu(self) -> None:
        self.model.train()
        x = torch.randn(16, 69)
        y = torch.randint(0, 7, (16,))
        before = self.model.classifier.weight.detach().clone()
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        loss = nn.CrossEntropyLoss()(self.model(x), y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()
        delta = (self.model.classifier.weight.detach() - before).norm().item()
        self.assertGreater(delta, 0.0)

    def test_cuda_execution_if_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable on this host")
        m = FedGuardCNN1D(num_features=69, num_classes=7).cuda()
        x = torch.randn(32, 69, device="cuda")
        y = torch.randint(0, 7, (32,), device="cuda")
        out = m(x)
        self.assertEqual(out.shape, (32, 7))
        self.assertTrue(torch.isfinite(out).all())
        loss = nn.CrossEntropyLoss()(out, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_checkpoint_save_load_consistency(self) -> None:
        self.model.eval()
        x = torch.randn(10, 69)
        with torch.no_grad():
            expected = self.model(x)

        classes = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
        features = [f"f_{i}" for i in range(69)]
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "test_ckpt.pt"
            save_checkpoint(ckpt_path, self.model, classes, features, epoch=3, metrics={"macro_f1": 0.9})
            reloaded, meta = load_checkpoint(ckpt_path, device="cpu")
            with torch.no_grad():
                actual = reloaded(x)
            self.assertEqual(meta["epoch"], 3)
            self.assertEqual(meta["class_names"], classes)
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_feature_extractor_and_classifier_head_separation(self) -> None:
        fe_keys = set(self.model.feature_extractor_state_keys())
        cl_keys = set(self.model.classifier_state_keys())
        self.assertTrue(len(fe_keys) > 0)
        self.assertEqual(cl_keys, {"classifier.weight", "classifier.bias"})
        self.assertEqual(len(fe_keys & cl_keys), 0)
        self.assertEqual(self.model.classifier.weight.shape, (7, 64))
        self.assertEqual(self.model.classifier.bias.shape, (7,))

    def test_evaluation_metrics_and_confusion_matrix(self) -> None:
        classes = ["BENIGN", "DDoS", "DoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
        y_true = np.array([0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
        y_pred = np.array([0, 1, 1, 2, 3, 4, 5, 6], dtype=np.int64)
        m = compute_classification_metrics(y_true, y_pred, classes, loss=0.25)
        self.assertEqual(np.asarray(m["confusion_matrix"]).shape, (7, 7))
        self.assertAlmostEqual(m["accuracy"], 7 / 8, places=5)
        self.assertAlmostEqual(m["loss"], 0.25, places=5)
        self.assertEqual(len(m["per_class"]), 7)
        self.assertEqual(m["per_class"]["BENIGN"]["support"], 2)


class TestPhase4Artifacts(unittest.TestCase):
    def test_reports_metrics_and_checkpoint_valid(self) -> None:
        metrics_path = REPORTS_DIR / "phase4_metrics.json"
        self.assertTrue(metrics_path.exists(), "Run run_local_training.py first.")
        data = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.assertEqual(data["dataset_source"], "dev_100k")
        self.assertTrue(data["smoke_checks"]["cpu"]["ok"])
        self.assertLess(data["reload_consistency_max_abs_diff"], 1e-6)
        self.assertGreater(data["classifier_weight_update_norm"], 0.0)
        self.assertTrue((REPORTS_DIR / "phase4_cnn_architecture.md").exists())
        self.assertTrue((REPORTS_DIR / "phase4_training_report.md").exists())

        val_m = data["validation_metrics_best_ckpt"]
        self.assertEqual(np.asarray(val_m["confusion_matrix"]).shape, (7, 7))
        self.assertTrue(0.0 <= val_m["accuracy"] <= 1.0)
        self.assertTrue(0.0 <= val_m["macro_f1"] <= 1.0)
        self.assertTrue(np.isfinite(val_m["loss"]))

        ckpt_path = ROOT / data["checkpoint_path"]
        self.assertTrue(ckpt_path.exists())
        model, ckpt = load_checkpoint(ckpt_path, device="cpu")
        feature_list = json.loads((ARTIFACTS_DIR / "feature_list.json").read_text(encoding="utf-8"))
        self.assertEqual(ckpt["feature_columns"], feature_list)

        # Verify reloaded checkpoint produces finite predictions on dev_100k batch
        X_val = np.load(ROOT / "data" / "processed" / "subsets" / "dev_100k" / "X_val.npy", mmap_mode="r")
        y_val = np.load(ROOT / "data" / "processed" / "subsets" / "dev_100k" / "y_val.npy", mmap_mode="r")
        batch_m = evaluate_model_memmap(
            model, X_val[:64], y_val[:64], ckpt["class_names"], torch.device("cpu"), batch_size=32
        )
        self.assertTrue(np.isfinite(batch_m["loss"]))

        for fig_rel in data["figures"]:
            fig_path = ROOT / fig_rel
            self.assertTrue(fig_path.exists(), f"Missing figure: {fig_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
