"""Phase 5: Independent sequential local training for federated clients.

No aggregation algorithm is implemented here. Every client is initialized from
an identical deep-copied global state_dict and trained completely independently
using its own index-backed memmap partition view.
"""

from __future__ import annotations

import gc
import hashlib
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn

from src.models.cnn1d import FedGuardCNN1D, build_model_from_config, save_checkpoint
from src.partitioning import ClientPartitionView
from src.training.local_trainer import (
    evaluate_model_memmap,
    get_hardware_snapshot,
    iter_memmap_batches,
    set_deterministic_seed,
)


def clone_state_dict_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return an isolated CPU deep copy of a PyTorch state_dict."""
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 hash over parameter names, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def check_state_dict_finite(state_dict: dict[str, torch.Tensor]) -> None:
    """Raise RuntimeError if any floating-point tensor contains NaN or Inf."""
    for key, tensor in state_dict.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in model parameter/buffer {key!r}")


def compute_parameter_delta_summary(
    init_state: dict[str, torch.Tensor],
    trained_state: dict[str, torch.Tensor],
    num_classes: int,
) -> dict[str, Any]:
    """Measure L2 parameter changes between common initialization and a trained client model."""
    total_sq = 0.0
    fe_sq = 0.0
    cls_sq = 0.0
    per_layer_l2: dict[str, float] = {}

    for key in init_state.keys():
        if not init_state[key].is_floating_point():
            continue
        diff = (trained_state[key].detach().cpu().float() - init_state[key].detach().cpu().float())
        sq = float((diff * diff).sum().item())
        per_layer_l2[key] = round(float(sq**0.5), 6)
        total_sq += sq
        if key.startswith("classifier."):
            cls_sq += sq
        elif key.startswith("feature_extractor."):
            fe_sq += sq

    # Per-class classifier row + bias L2 delta norms (informative for later class-aware aggregation)
    w_diff = (trained_state["classifier.weight"].detach().cpu().float() - init_state["classifier.weight"].detach().cpu().float())
    b_diff = (trained_state["classifier.bias"].detach().cpu().float() - init_state["classifier.bias"].detach().cpu().float())
    per_class_head_delta: dict[str, float] = {}
    for k in range(num_classes):
        row_sq = float((w_diff[k] * w_diff[k]).sum().item() + (b_diff[k] * b_diff[k]).item())
        per_class_head_delta[str(k)] = round(float(row_sq**0.5), 6)

    return {
        "total_l2_delta": round(float(total_sq**0.5), 6),
        "feature_extractor_l2_delta": round(float(fe_sq**0.5), 6),
        "classifier_head_l2_delta": round(float(cls_sq**0.5), 6),
        "per_class_classifier_row_l2_delta": per_class_head_delta,
        "per_layer_l2_delta": per_layer_l2,
    }


def check_model_compatibility(
    init_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    expected_num_classes: int,
) -> dict[str, Any]:
    """Verify all client models share identical keys, order, shapes, dtypes, and output dims."""
    ref_keys = list(init_state.keys())
    all_compatible = True
    issues: list[str] = []
    param_specs: dict[str, dict[str, Any]] = {
        k: {"shape": list(init_state[k].shape), "dtype": str(init_state[k].dtype)} for k in ref_keys
    }

    if list(init_state["classifier.weight"].shape)[0] != expected_num_classes:
        all_compatible = False
        issues.append(f"Initial classifier.weight output dim != {expected_num_classes}")
    if list(init_state["classifier.bias"].shape)[0] != expected_num_classes:
        all_compatible = False
        issues.append(f"Initial classifier.bias output dim != {expected_num_classes}")

    per_client_checks: list[dict[str, Any]] = []
    for cid, cstate in enumerate(client_states):
        c_keys = list(cstate.keys())
        keys_match = c_keys == ref_keys
        shape_mismatches = []
        dtype_mismatches = []
        finite_ok = True

        if keys_match:
            for k in ref_keys:
                if tuple(cstate[k].shape) != tuple(init_state[k].shape):
                    shape_mismatches.append(k)
                if cstate[k].dtype != init_state[k].dtype:
                    dtype_mismatches.append(k)
                if cstate[k].is_floating_point() and not torch.isfinite(cstate[k]).all():
                    finite_ok = False
        else:
            issues.append(f"client_{cid}: key list/order mismatch")

        if shape_mismatches:
            issues.append(f"client_{cid}: shape mismatch in {shape_mismatches}")
        if dtype_mismatches:
            issues.append(f"client_{cid}: dtype mismatch in {dtype_mismatches}")
        if not finite_ok:
            issues.append(f"client_{cid}: non-finite values detected")

        client_ok = keys_match and not shape_mismatches and not dtype_mismatches and finite_ok
        if not client_ok:
            all_compatible = False

        per_client_checks.append(
            {
                "client_id": cid,
                "compatible": client_ok,
                "keys_match": keys_match,
                "shape_mismatches": shape_mismatches,
                "dtype_mismatches": dtype_mismatches,
                "all_finite": finite_ok,
                "classifier_output_dim": int(cstate["classifier.bias"].shape[0]) if "classifier.bias" in cstate else -1,
            }
        )

    return {
        "all_compatible": all_compatible,
        "num_clients_checked": len(client_states),
        "num_state_tensors": len(ref_keys),
        "expected_num_classes": expected_num_classes,
        "issues": issues,
        "per_client": per_client_checks,
        "parameter_specs": param_specs,
    }


def _summarize_present_class_metrics(
    eval_metrics: dict[str, Any],
    class_names: list[str],
) -> dict[str, Any]:
    """Compute macro metrics restricted to classes with validation support > 0."""
    present_f1s: list[float] = []
    present_precs: list[float] = []
    present_recs: list[float] = []
    zero_support: list[str] = []
    present_names: list[str] = []

    for cname in class_names:
        m = eval_metrics["per_class"][cname]
        if int(m["support"]) > 0:
            present_names.append(cname)
            present_f1s.append(float(m["f1"]))
            present_precs.append(float(m["precision"]))
            present_recs.append(float(m["recall"]))
        else:
            zero_support.append(cname)

    return {
        "present_val_classes": present_names,
        "zero_support_val_classes": zero_support,
        "macro_precision_present": round(float(np.mean(present_precs)), 6) if present_precs else 0.0,
        "macro_recall_present": round(float(np.mean(present_recs)), 6) if present_recs else 0.0,
        "macro_f1_present": round(float(np.mean(present_f1s)), 6) if present_f1s else 0.0,
    }


def train_single_client(
    client_id: int,
    alpha: float,
    model_cfg: dict[str, Any],
    init_state_cpu: dict[str, torch.Tensor],
    expected_init_hash: str,
    train_view: ClientPartitionView,
    val_view: ClientPartitionView,
    class_names: list[str],
    feature_columns: list[str],
    device: torch.device,
    local_epochs: int = 1,
    batch_size: int = 32,
    eval_batch_size: int = 256,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train one client strictly from init_state_cpu without modifying init_state_cpu."""
    num_classes = len(class_names)
    client_seed = seed + client_id * 101
    set_deterministic_seed(client_seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model: FedGuardCNN1D = build_model_from_config(model_cfg)
    model.load_state_dict(clone_state_dict_cpu(init_state_cpu), strict=True)
    init_hash = state_dict_sha256(model.state_dict())
    if init_hash != expected_init_hash:
        raise RuntimeError(
            f"Client {client_id} initial hash mismatch: {init_hash} != {expected_init_hash}"
        )

    model.to(device)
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
    train_bc = train_view.class_counts(num_classes)
    val_bc = val_view.class_counts(num_classes)
    train_class_counts = {class_names[k]: int(train_bc[k]) for k in range(num_classes)}
    val_class_counts = {class_names[k]: int(val_bc[k]) for k in range(num_classes)}
    missing_train_classes = [class_names[k] for k in range(num_classes) if train_bc[k] == 0]
    missing_val_classes = [class_names[k] for k in range(num_classes) if val_bc[k] == 0]

    epoch_history: list[dict[str, Any]] = []
    peak_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    final_val_metrics: dict[str, Any] | None = None
    t0 = time.perf_counter()

    for ep in range(1, local_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for xb, yb in iter_memmap_batches(
            train_view._X_mmap,
            train_view._y_all,
            batch_size=batch_size,
            shuffle=True,
            seed=client_seed + ep,
            indices=train_view.indices,
        ):
            xb_dev = xb.to(device, non_blocking=False)
            yb_dev = yb.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_dev)
            loss = criterion(logits, yb_dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Client {client_id} non-finite loss at epoch {ep}: {loss.item()}")
            loss.backward()
            optimizer.step()

            bs = len(yb)
            running_loss += float(loss.item()) * bs
            running_correct += int((torch.argmax(logits, dim=1) == yb_dev).sum().item())
            running_total += bs

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_metrics = evaluate_model_memmap(
            model,
            val_view._X_mmap,
            val_view._y_all,
            class_names,
            device,
            batch_size=eval_batch_size,
            indices=val_view.indices,
        )
        present_summary = _summarize_present_class_metrics(val_metrics, class_names)
        final_val_metrics = val_metrics

        peak_rss_mb = max(peak_rss_mb, psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
        ep_sec = round(time.perf_counter() - ep_t0, 2)

        epoch_history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1_present": present_summary["macro_f1_present"],
                "val_macro_f1_all7": val_metrics["macro_f1"],
                "epoch_seconds": ep_sec,
            }
        )
        if verbose:
            print(
                f"  [Client {client_id} | Ep {ep}/{local_epochs}] "
                f"n_tr={len(train_view):,} loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_F1_present={present_summary['macro_f1_present']:.4f} ({ep_sec:.1f}s)"
            )

    runtime_s = round(time.perf_counter() - t0, 2)
    trained_state_cpu = clone_state_dict_cpu(model.state_dict())
    check_state_dict_finite(trained_state_cpu)
    final_hash = state_dict_sha256(trained_state_cpu)
    delta_summary = compute_parameter_delta_summary(init_state_cpu, trained_state_cpu, num_classes)

    assert final_val_metrics is not None
    present_final = _summarize_present_class_metrics(final_val_metrics, class_names)
    hw_snap = get_hardware_snapshot(device)
    hw_snap["peak_process_rss_mb"] = round(max(peak_rss_mb, hw_snap["process_rss_mb"]), 2)

    client_record: dict[str, Any] = {
        "client_id": client_id,
        "alpha": float(alpha),
        "client_seed": client_seed,
        "num_train_samples": int(len(train_view)),
        "num_val_samples": int(len(val_view)),
        "local_epochs": int(local_epochs),
        "train_class_counts": train_class_counts,
        "val_class_counts": val_class_counts,
        "missing_train_classes": missing_train_classes,
        "missing_val_classes": missing_val_classes,
        "initial_weight_hash": init_hash,
        "final_weight_hash": final_hash,
        "weights_changed": final_hash != init_hash,
        "parameter_deltas": delta_summary,
        "epoch_history": epoch_history,
        "final_val_accuracy": final_val_metrics["accuracy"],
        "final_val_loss": final_val_metrics["loss"],
        "final_val_macro_f1_present": present_final["macro_f1_present"],
        "final_val_precision_macro_present": present_final["macro_precision_present"],
        "final_val_recall_macro_present": present_final["macro_recall_present"],
        "final_val_macro_f1_all7": final_val_metrics["macro_f1"],
        "present_val_classes": present_final["present_val_classes"],
        "zero_support_val_classes": present_final["zero_support_val_classes"],
        "per_class_val_metrics": final_val_metrics["per_class"],
        "runtime_seconds": runtime_s,
        "hardware": hw_snap,
    }

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            model,
            class_names=class_names,
            feature_columns=feature_columns,
            epoch=local_epochs,
            metrics={
                "val_loss": final_val_metrics["loss"],
                "val_accuracy": final_val_metrics["accuracy"],
                "val_macro_f1_present": present_final["macro_f1_present"],
                "val_macro_f1_all7": final_val_metrics["macro_f1"],
            },
            extra={
                "client_id": client_id,
                "alpha": float(alpha),
                "num_train_samples": int(len(train_view)),
                "train_class_counts": train_class_counts,
                "initial_weight_hash": init_hash,
                "final_weight_hash": final_hash,
            },
        )
        client_record["checkpoint_path"] = str(checkpoint_path)
        client_record["checkpoint_size_kb"] = round(checkpoint_path.stat().st_size / 1024.0, 2)

    # Free GPU/CPU memory sequentially between clients
    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return trained_state_cpu, client_record


def run_independent_clients_experiment(
    model_cfg: dict[str, Any],
    train_views: list[ClientPartitionView],
    val_views: list[ClientPartitionView],
    class_names: list[str],
    feature_columns: list[str],
    alpha: float,
    device: torch.device,
    save_dir: Path,
    local_epochs: int = 1,
    batch_size: int = 32,
    eval_batch_size: int = 256,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Initialize ONE global model and train all clients independently from its exact weights."""
    if len(train_views) != len(val_views):
        raise ValueError("train_views and val_views count mismatch.")
    save_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    set_deterministic_seed(seed)
    init_model = build_model_from_config(model_cfg)
    init_state_cpu = clone_state_dict_cpu(init_model.state_dict())
    global_init_hash = state_dict_sha256(init_state_cpu)

    init_ckpt_path = save_dir / "init_model.pt"
    save_checkpoint(
        init_ckpt_path,
        init_model,
        class_names=class_names,
        feature_columns=feature_columns,
        epoch=0,
        metrics={},
        extra={"alpha": float(alpha), "global_init_hash": global_init_hash},
    )
    del init_model
    gc.collect()

    client_states: list[dict[str, torch.Tensor]] = []
    client_records: list[dict[str, Any]] = []
    peak_rss_mb = 0.0
    peak_gpu_alloc_mb = 0.0
    peak_gpu_res_mb = 0.0

    for cid, (tv, vv) in enumerate(zip(train_views, val_views)):
        ckpt_path = save_dir / f"client_{cid}.pt"
        c_state, c_rec = train_single_client(
            client_id=cid,
            alpha=alpha,
            model_cfg=model_cfg,
            init_state_cpu=init_state_cpu,
            expected_init_hash=global_init_hash,
            train_view=tv,
            val_view=vv,
            class_names=class_names,
            feature_columns=feature_columns,
            device=device,
            local_epochs=local_epochs,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
            checkpoint_path=ckpt_path,
            verbose=verbose,
        )
        client_states.append(c_state)
        client_records.append(c_rec)
        peak_rss_mb = max(peak_rss_mb, c_rec["hardware"]["peak_process_rss_mb"])
        peak_gpu_alloc_mb = max(peak_gpu_alloc_mb, c_rec["hardware"]["gpu_peak_allocated_mb"])
        peak_gpu_res_mb = max(peak_gpu_res_mb, c_rec["hardware"]["gpu_peak_reserved_mb"])

    # Verify all clients started from the exact same initialization hash
    all_init_hashes_identical = all(r["initial_weight_hash"] == global_init_hash for r in client_records)
    # Verify final client hashes differ (trained on different Non-IID local datasets)
    unique_final_hashes = len({r["final_weight_hash"] for r in client_records})
    compat = check_model_compatibility(init_state_cpu, client_states, expected_num_classes=len(class_names))
    total_runtime_s = round(time.perf_counter() - t_all, 2)

    return {
        "alpha": float(alpha),
        "num_clients": len(train_views),
        "seed": int(seed),
        "local_epochs": int(local_epochs),
        "batch_size": int(batch_size),
        "device": str(device),
        "global_init_hash": global_init_hash,
        "init_checkpoint_path": str(init_ckpt_path),
        "all_init_hashes_identical": all_init_hashes_identical,
        "unique_final_hashes": unique_final_hashes,
        "all_weights_changed": all(r["weights_changed"] for r in client_records),
        "total_runtime_seconds": total_runtime_s,
        "resource_usage": {
            "peak_process_rss_mb": round(peak_rss_mb, 2),
            "peak_gpu_allocated_mb": round(peak_gpu_alloc_mb, 2),
            "peak_gpu_reserved_mb": round(peak_gpu_res_mb, 2),
            "system_total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "system_available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            "total_runtime_seconds": total_runtime_s,
        },
        "compatibility": compat,
        "clients": client_records,
    }
