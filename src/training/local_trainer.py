"""Reusable local training pipeline for FedGuard 1D CNN (memory-mapped, GPU/CPU).

Supports sequential mini-batch loading from NumPy memory-mapped arrays with optional
client index slicing so subsequent phases can reuse the exact same local trainer.
"""

from __future__ import annotations

import copy
import os
import random
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import psutil
import torch
import torch.nn as nn

from src.evaluation import compute_classification_metrics
from src.models.cnn1d import FedGuardCNN1D, save_checkpoint


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(preference: str = "auto") -> torch.device:
    pref = preference.strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            print("[WARN] CUDA requested but unavailable; falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}")


def get_hardware_snapshot(device: torch.device) -> dict[str, Any]:
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    snap: dict[str, Any] = {
        "device": str(device),
        "process_rss_mb": rss_mb,
        "system_total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "system_available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
    }
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(device)
        snap.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "gpu_total_vram_mb": round(total_b / (1024**2), 2),
                "gpu_free_vram_mb": round(free_b / (1024**2), 2),
                "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
                "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
            }
        )
    else:
        snap.update(
            {
                "gpu_name": None,
                "gpu_total_vram_mb": 0.0,
                "gpu_free_vram_mb": 0.0,
                "gpu_peak_allocated_mb": 0.0,
                "gpu_peak_reserved_mb": 0.0,
            }
        )
    return snap


def iter_memmap_batches(
    X_mmap: np.ndarray,
    y_mmap: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
    indices: np.ndarray | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield mini-batches as CPU tensors without copying the full dataset into RAM or VRAM."""
    if indices is None:
        pool = np.arange(len(y_mmap), dtype=np.int64)
    else:
        pool = np.asarray(indices, dtype=np.int64)

    n = len(pool)
    if n == 0:
        raise ValueError("Cannot iterate batches over an empty dataset.")

    if shuffle:
        rng = np.random.default_rng(seed)
        pool = pool.copy()
        rng.shuffle(pool)

    for start in range(0, n, batch_size):
        batch_idx = pool[start : start + batch_size]
        xb = np.asarray(X_mmap[batch_idx], dtype=np.float32)
        yb = np.asarray(y_mmap[batch_idx], dtype=np.int64)
        yield torch.from_numpy(xb), torch.from_numpy(yb)


def run_smoke_checks(
    model: FedGuardCNN1D,
    X_mmap: np.ndarray,
    y_mmap: np.ndarray,
    num_features: int,
    num_classes: int,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verify input shape, finite values, label bounds, forward/backward pass, and parameter update."""
    dev = device or torch.device("cpu")
    check_model = copy.deepcopy(model).to(dev)
    check_model.train()

    xb, yb = next(iter_memmap_batches(X_mmap, y_mmap, batch_size=min(batch_size, len(y_mmap)), shuffle=False))
    if xb.shape[1] != num_features:
        raise ValueError(f"Expected {num_features} features, got {xb.shape[1]}")
    if not torch.isfinite(xb).all():
        raise ValueError("Non-finite values found in smoke-test input batch!")
    if int(yb.min().item()) < 0 or int(yb.max().item()) >= num_classes:
        raise ValueError(f"Labels out of valid range [0, {num_classes - 1}]")

    xb_dev = xb.to(dev)
    yb_dev = yb.to(dev)
    before_w = check_model.classifier.weight.detach().clone()

    opt = torch.optim.AdamW(check_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    opt.zero_grad(set_to_none=True)
    logits = check_model(xb_dev)
    if logits.shape != (len(xb), num_classes):
        raise ValueError(f"Expected logits shape {(len(xb), num_classes)}, got {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits produced in smoke test!")

    loss = criterion(logits, yb_dev)
    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite loss in smoke test: {loss.item()}")
    loss.backward()
    opt.step()

    delta_norm = float((check_model.classifier.weight.detach() - before_w).norm().item())
    if delta_norm <= 0.0:
        raise RuntimeError("Model parameters did not update during smoke test!")

    return {
        "device": str(dev),
        "batch_shape": list(xb.shape),
        "logits_shape": list(logits.shape),
        "label_min": int(yb.min().item()),
        "label_max": int(yb.max().item()),
        "input_finite": True,
        "logits_finite": True,
        "loss_value": round(float(loss.item()), 6),
        "param_update_l2_norm": round(delta_norm, 6),
        "ok": True,
    }


@torch.no_grad()
def evaluate_model_memmap(
    model: FedGuardCNN1D,
    X_mmap: np.ndarray,
    y_mmap: np.ndarray,
    class_names: list[str],
    device: torch.device,
    batch_size: int = 256,
    indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a model sequentially over a memmap split and return full metrics."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    for xb, yb in iter_memmap_batches(X_mmap, y_mmap, batch_size=batch_size, shuffle=False, indices=indices):
        xb_dev = xb.to(device, non_blocking=False)
        yb_dev = yb.to(device, non_blocking=False)
        logits = model(xb_dev)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits encountered during evaluation!")
        batch_loss = float(criterion(logits, yb_dev).item())
        total_loss += batch_loss
        total_samples += len(yb)
        preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
        targets_all.append(yb.numpy())

    avg_loss = total_loss / max(1, total_samples)
    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    return compute_classification_metrics(y_true, y_pred, class_names=class_names, loss=avg_loss)


def train_local_model(
    model: FedGuardCNN1D,
    X_train_mmap: np.ndarray,
    y_train_mmap: np.ndarray,
    X_val_mmap: np.ndarray | None,
    y_val_mmap: np.ndarray | None,
    class_names: list[str],
    feature_columns: list[str],
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 32,
    eval_batch_size: int = 256,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 4,
    early_stopping_metric: str = "macro_f1",
    min_delta: float = 5e-4,
    seed: int = 42,
    checkpoint_path: Path | None = None,
    train_indices: np.ndarray | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train model using standard CrossEntropyLoss with optional validation early stopping."""
    set_deterministic_seed(seed)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    opt_key = optimizer_name.strip().lower()
    if opt_key == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif opt_key == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name!r}")

    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_metrics: dict[str, Any] | None = None
    best_score = -float("inf") if early_stopping_metric == "macro_f1" else float("inf")
    patience_counter = 0
    peak_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    init_state_sample = model.classifier.weight.detach().clone()

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for xb, yb in iter_memmap_batches(
            X_train_mmap,
            y_train_mmap,
            batch_size=batch_size,
            shuffle=True,
            seed=seed + epoch,
            indices=train_indices,
        ):
            xb_dev = xb.to(device, non_blocking=False)
            yb_dev = yb.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_dev)
            loss = criterion(logits, yb_dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()

            bs = len(yb)
            running_loss += float(loss.item()) * bs
            running_correct += int((torch.argmax(logits, dim=1) == yb_dev).sum().item())
            running_total += bs

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        ep_secs = round(time.perf_counter() - ep_t0, 2)
        peak_rss_mb = max(peak_rss_mb, psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "epoch_seconds": ep_secs,
        }

        if X_val_mmap is not None and y_val_mmap is not None:
            val_metrics = evaluate_model_memmap(
                model, X_val_mmap, y_val_mmap, class_names, device, batch_size=eval_batch_size
            )
            row.update(
                {
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                }
            )

            if early_stopping_metric == "macro_f1":
                score = float(val_metrics["macro_f1"])
                improved = score > best_score + min_delta
            elif early_stopping_metric == "val_loss":
                score = float(val_metrics["loss"])
                improved = score < best_score - min_delta
            else:
                raise ValueError(f"Unsupported early_stopping_metric: {early_stopping_metric!r}")

            if improved or best_state is None:
                best_score = score
                best_epoch = epoch
                best_val_metrics = val_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                if checkpoint_path is not None:
                    save_checkpoint(
                        checkpoint_path,
                        model,
                        class_names=class_names,
                        feature_columns=feature_columns,
                        epoch=epoch,
                        metrics=val_metrics,
                    )
                marker = " *best*"
            else:
                patience_counter += 1
                marker = ""

            if verbose:
                print(
                    f"[Epoch {epoch:02d}/{epochs:02d}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f} ({ep_secs:.1f}s){marker}"
                )
            history.append(row)

            if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"[EarlyStopping] Stopped at epoch {epoch} (best epoch: {best_epoch}).")
                break
        else:
            if verbose:
                print(
                    f"[Epoch {epoch:02d}/{epochs:02d}] "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} ({ep_secs:.1f}s)"
                )
            history.append(row)

    total_runtime_s = round(time.perf_counter() - t_start, 2)
    param_delta = float((model.classifier.weight.detach() - init_state_sample).norm().item())

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    hw_end = get_hardware_snapshot(device)
    hw_end["peak_process_rss_mb"] = round(max(peak_rss_mb, hw_end["process_rss_mb"]), 2)

    return {
        "history": history,
        "epochs_completed": len(history),
        "best_epoch": best_epoch if best_state is not None else len(history),
        "best_val_metrics": best_val_metrics,
        "training_runtime_seconds": total_runtime_s,
        "classifier_weight_update_norm": round(param_delta, 6),
        "hardware": hw_end,
    }
