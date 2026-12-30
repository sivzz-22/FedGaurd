"""Phase 7: FedGuard Class-Aware Federated Aggregation.

Proposed contribution:
  A. Shared feature extractor (feature_extractor.*):
     - Floating-point parameters & floating-point BatchNorm buffers use standard
       sample-count-weighted FedAvg (p_k = n_k / sum_j(n_j)) in float64 precision.
     - Integer buffers (e.g., num_batches_tracked) use deterministic elementwise max
       (same explicit policy as Phase 6).
  B. Classification head (classifier.weight [C, D], classifier.bias [C]):
     - For each class c independently, only clients with training sample count
       n_kc > 0 participate.
     - Weight each eligible client row & bias by:
           w_kc = n_kc / sum_{j: n_jc > 0}(n_jc)
     - Clients with n_kc == 0 receive weight 0.0 and CANNOT influence class c.
     - If NO client has training samples of class c, retain the previous global
       classifier weight row and bias for class c verbatim.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from src.federated.fedavg import compute_sample_weights
from src.models.cnn1d import build_model_from_config, save_checkpoint
from src.partitioning import ClientPartitionView
from src.training.client_trainer import (
    check_state_dict_finite,
    clone_state_dict_cpu,
    state_dict_sha256,
    train_single_client,
)
from src.training.local_trainer import (
    evaluate_model_memmap,
    get_hardware_snapshot,
    set_deterministic_seed,
)


def compute_class_aware_weights(client_class_counts: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute normalized per-class aggregation weights of shape [num_classes, num_clients].

    Args:
        client_class_counts: integer matrix of shape [num_clients, num_classes]
            containing actual LOCAL TRAINING sample counts.

    Returns:
        weights: float64 array of shape [num_classes, num_clients] where row c sums
            to 1.0 over eligible clients (n_kc > 0), or is all zeros if no client
            has samples for class c.
        zero_support_classes: list of class indices where sum_k n_kc == 0.
    """
    counts = np.asarray(client_class_counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError(f"Expected 2D [num_clients, num_classes] counts, got shape {counts.shape}")
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("client_class_counts must contain finite non-negative numbers.")

    num_clients, num_classes = counts.shape
    weights = np.zeros((num_classes, num_clients), dtype=np.float64)
    zero_support: list[int] = []

    for c in range(num_classes):
        col = counts[:, c]
        denom = float(col.sum())
        if denom <= 0.0:
            zero_support.append(c)
            continue
        w = col / denom
        if np.any(w < 0.0) or not np.isclose(w.sum(), 1.0, atol=1e-12):
            raise RuntimeError(f"Invalid class-aware weights for class {c}: {w}")
        weights[c] = w

    return weights, zero_support


def aggregate_fedguard(
    prev_global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    client_sample_counts: list[int],
    client_class_counts: np.ndarray,
    class_names: list[str] | None = None,
    int_buffer_policy: str = "max",
    weight_key: str = "classifier.weight",
    bias_key: str = "classifier.bias",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Aggregate client state_dicts using FedGuard class-aware aggregation.

    Never mutates prev_global_state or any input client state_dict.
    """
    if len(client_states) == 0:
        raise ValueError("client_states cannot be empty.")
    num_clients = len(client_states)
    if len(client_sample_counts) != num_clients:
        raise ValueError("client_sample_counts length mismatch with client_states.")
    if int_buffer_policy != "max":
        raise ValueError(f"Unsupported int_buffer_policy: {int_buffer_policy!r} (expected 'max').")

    counts_mat = np.asarray(client_class_counts, dtype=np.int64)
    if counts_mat.ndim != 2 or counts_mat.shape[0] != num_clients:
        raise ValueError(f"client_class_counts must have shape [{num_clients}, num_classes], got {counts_mat.shape}")
    num_classes = counts_mat.shape[1]

    # Consistency check: each client's class counts must sum to its total training sample count
    for cid in range(num_clients):
        if int(counts_mat[cid].sum()) != int(client_sample_counts[cid]):
            raise ValueError(
                f"Client {cid} class count sum ({int(counts_mat[cid].sum())}) != "
                f"sample count ({int(client_sample_counts[cid])})"
            )

    t0 = time.perf_counter()
    shared_weights = compute_sample_weights(client_sample_counts)
    class_weights, zero_support_classes = compute_class_aware_weights(counts_mat)

    ref_keys = list(prev_global_state.keys())
    if weight_key not in prev_global_state or bias_key not in prev_global_state:
        raise ValueError(f"Expected classifier keys {weight_key!r} and {bias_key!r} in state_dict.")
    if prev_global_state[weight_key].shape[0] != num_classes or prev_global_state[bias_key].shape[0] != num_classes:
        raise ValueError(
            f"Classifier output dim mismatch with num_classes={num_classes}: "
            f"W={tuple(prev_global_state[weight_key].shape)}, b={tuple(prev_global_state[bias_key].shape)}"
        )

    # Validate strict compatibility and finiteness across all clients
    for cid, cstate in enumerate(client_states):
        if list(cstate.keys()) != ref_keys:
            raise ValueError(f"Client {cid} state_dict keys/order mismatch with global state.")
        for k in ref_keys:
            t = cstate[k]
            if tuple(t.shape) != tuple(prev_global_state[k].shape):
                raise ValueError(f"Client {cid} shape mismatch for {k!r}.")
            if t.dtype != prev_global_state[k].dtype:
                raise ValueError(f"Client {cid} dtype mismatch for {k!r}.")
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise ValueError(f"Client {cid} has non-finite values in {k!r}.")

    aggregated: dict[str, torch.Tensor] = {}
    float_shared_keys: list[str] = []
    int_buffer_keys: list[str] = []

    # A. Shared feature extractor (all keys except classifier weight and bias)
    for k in ref_keys:
        if k in (weight_key, bias_key):
            continue
        ref_t = prev_global_state[k]
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float64)
            for cid, cstate in enumerate(client_states):
                w_k = float(shared_weights[cid])
                if w_k > 0.0:
                    acc.add_(cstate[k].detach().cpu().to(dtype=torch.float64), alpha=w_k)
            out_t = acc.to(dtype=ref_t.dtype)
            if not torch.isfinite(out_t).all():
                raise RuntimeError(f"Non-finite aggregated shared tensor for {k!r}")
            aggregated[k] = out_t
            float_shared_keys.append(k)
        else:
            stacked = torch.stack([cs[k].detach().cpu() for cs in client_states], dim=0)
            aggregated[k] = torch.max(stacked, dim=0).values.to(dtype=ref_t.dtype)
            int_buffer_keys.append(k)

    # B & C. Class-aware classifier weight rows & biases
    prev_w = prev_global_state[weight_key].detach().cpu()
    prev_b = prev_global_state[bias_key].detach().cpu()
    new_w = torch.empty_like(prev_w)
    new_b = torch.empty_like(prev_b)

    names = class_names if class_names is not None else [f"class_{c}" for c in range(num_classes)]
    per_class_diagnostics: dict[str, dict[str, Any]] = {}

    for c in range(num_classes):
        cname = names[c]
        eligible = [cid for cid in range(num_clients) if counts_mat[cid, c] > 0]
        if len(eligible) == 0:
            # D. Retain previous global classifier row and bias verbatim
            new_w[c] = prev_w[c].clone()
            new_b[c] = prev_b[c].clone()
            retained = True
            row_l2_delta = 0.0
            bias_abs_delta = 0.0
        else:
            row_acc = torch.zeros(prev_w[c].shape, dtype=torch.float64)
            bias_acc = torch.zeros((), dtype=torch.float64)
            for cid in eligible:
                w_kc = float(class_weights[c, cid])
                row_acc.add_(client_states[cid][weight_key][c].detach().cpu().to(dtype=torch.float64), alpha=w_kc)
                bias_acc.add_(client_states[cid][bias_key][c].detach().cpu().to(dtype=torch.float64), alpha=w_kc)
            new_w[c] = row_acc.to(dtype=prev_w.dtype)
            new_b[c] = bias_acc.to(dtype=prev_b.dtype)
            retained = False
            row_l2_delta = float((new_w[c].float() - prev_w[c].float()).norm().item())
            bias_abs_delta = float(abs(float(new_b[c].item()) - float(prev_b[c].item())))

        per_class_diagnostics[cname] = {
            "class_id": c,
            "client_class_counts": [int(counts_mat[cid, c]) for cid in range(num_clients)],
            "total_class_samples": int(counts_mat[:, c].sum()),
            "eligible_client_ids": eligible,
            "num_contributing_clients": len(eligible),
            "class_aware_weights": [round(float(class_weights[c, cid]), 10) for cid in range(num_clients)],
            "fedavg_sample_weights_for_comparison": [round(float(shared_weights[cid]), 10) for cid in range(num_clients)],
            "weight_sum": round(float(class_weights[c].sum()), 12),
            "retained_previous_global": retained,
            "classifier_row_l2_delta": round(row_l2_delta, 6),
            "classifier_bias_abs_delta": round(bias_abs_delta, 6),
        }

    # Preserve exact key ordering of prev_global_state
    ordered_agg: dict[str, torch.Tensor] = {}
    for k in ref_keys:
        if k == weight_key:
            ordered_agg[k] = new_w
        elif k == bias_key:
            ordered_agg[k] = new_b
        else:
            ordered_agg[k] = aggregated[k]

    check_state_dict_finite(ordered_agg)
    agg_time_s = round(time.perf_counter() - t0, 4)

    meta: dict[str, Any] = {
        "algorithm": "fedguard_class_aware",
        "num_clients": num_clients,
        "num_classes": num_classes,
        "sample_counts": [int(n) for n in client_sample_counts],
        "total_samples": int(sum(client_sample_counts)),
        "shared_extractor_weights": [round(float(w), 10) for w in shared_weights],
        "shared_weight_sum": round(float(shared_weights.sum()), 12),
        "zero_support_class_ids": zero_support_classes,
        "zero_support_class_names": [names[c] for c in zero_support_classes],
        "per_class": per_class_diagnostics,
        "num_float_shared_tensors": len(float_shared_keys),
        "int_buffer_keys": int_buffer_keys,
        "int_buffer_policy": int_buffer_policy,
        "bn_buffer_note": (
            "Shared feature extractor floating-point BatchNorm buffers use sample-count-weighted FedAvg "
            "in float64; integer num_batches_tracked buffers use elementwise max (matching Phase 6 policy)."
        ),
        "aggregation_runtime_seconds": agg_time_s,
    }
    return ordered_agg, meta


def _state_l2_delta(state_a: dict[str, torch.Tensor], state_b: dict[str, torch.Tensor]) -> float:
    sq = 0.0
    for k in state_a.keys():
        if state_a[k].is_floating_point():
            d = state_b[k].detach().cpu().float() - state_a[k].detach().cpu().float()
            sq += float((d * d).sum().item())
    return round(float(sq**0.5), 6)


def run_fedguard_experiment(
    model_cfg: dict[str, Any],
    train_views: list[ClientPartitionView],
    val_views: list[ClientPartitionView],
    X_global_val: np.ndarray,
    y_global_val: np.ndarray,
    X_global_test: np.ndarray | None,
    y_global_test: np.ndarray | None,
    class_names: list[str],
    feature_columns: list[str],
    alpha: float,
    device: torch.device,
    save_dir: Path,
    num_rounds: int = 5,
    local_epochs: int = 1,
    batch_size: int = 32,
    eval_batch_size: int = 256,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    int_buffer_policy: str = "max",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run sequential multi-round FedGuard class-aware FL with exact Phase 6 parity."""
    if len(train_views) != len(val_views) or len(train_views) == 0:
        raise ValueError("train_views and val_views must be non-empty and equal length.")
    save_dir.mkdir(parents=True, exist_ok=True)
    t_exp_start = time.perf_counter()
    num_classes = len(class_names)

    # Identical initial global weights as Phase 6 (same seed & architecture)
    set_deterministic_seed(seed)
    global_model = build_model_from_config(model_cfg)
    global_state = clone_state_dict_cpu(global_model.state_dict())
    init_global_hash = state_dict_sha256(global_state)

    init_ckpt_path = save_dir / "init_global.pt"
    save_checkpoint(
        init_ckpt_path,
        global_model,
        class_names=class_names,
        feature_columns=feature_columns,
        epoch=0,
        metrics={},
        extra={"algorithm": "fedguard_class_aware", "alpha": float(alpha), "global_hash": init_global_hash},
    )

    rounds_log: list[dict[str, Any]] = []
    best_round = 0
    best_val_macro_f1 = -1.0
    best_global_state: dict[str, torch.Tensor] | None = None
    best_global_val_metrics: dict[str, Any] | None = None
    total_local_train_s = 0.0
    total_agg_s = 0.0
    peak_rss_mb = 0.0
    peak_gpu_alloc_mb = 0.0
    peak_gpu_res_mb = 0.0
    all_rounds_init_verified = True
    all_rounds_weights_changed = True
    all_rounds_unmutated = True

    for r in range(1, num_rounds + 1):
        round_t0 = time.perf_counter()
        round_global_hash_before = state_dict_sha256(global_state)
        round_seed = seed + r * 1000
        if verbose:
            print(f"\n[FedGuard | Round {r}/{num_rounds}] global_hash={round_global_hash_before[:16]}...")

        client_states: list[dict[str, torch.Tensor]] = []
        client_counts: list[int] = []
        client_class_counts_list: list[np.ndarray] = []
        client_records: list[dict[str, Any]] = []
        round_local_s = 0.0

        for cid, (tv, vv) in enumerate(zip(train_views, val_views)):
            c_state, c_rec = train_single_client(
                client_id=cid,
                alpha=alpha,
                model_cfg=model_cfg,
                init_state_cpu=global_state,
                expected_init_hash=round_global_hash_before,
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
                seed=round_seed,
                checkpoint_path=None,
                verbose=verbose,
            )
            client_states.append(c_state)
            client_counts.append(int(len(tv)))
            # Actual local TRAINING class counts only (never val/test!)
            client_class_counts_list.append(tv.class_counts(num_classes))
            client_records.append(c_rec)
            round_local_s += c_rec["runtime_seconds"]
            peak_rss_mb = max(peak_rss_mb, c_rec["hardware"]["peak_process_rss_mb"])
            peak_gpu_alloc_mb = max(peak_gpu_alloc_mb, c_rec["hardware"]["gpu_peak_allocated_mb"])
            peak_gpu_res_mb = max(peak_gpu_res_mb, c_rec["hardware"]["gpu_peak_reserved_mb"])

        round_init_ok = all(rec["initial_weight_hash"] == round_global_hash_before for rec in client_records)
        all_rounds_init_verified = all_rounds_init_verified and round_init_ok

        pre_agg_hashes = [state_dict_sha256(cs) for cs in client_states]
        pre_prev_hash = state_dict_sha256(global_state)
        class_counts_mat = np.stack(client_class_counts_list, axis=0)

        new_global_state, agg_meta = aggregate_fedguard(
            prev_global_state=global_state,
            client_states=client_states,
            client_sample_counts=client_counts,
            client_class_counts=class_counts_mat,
            class_names=class_names,
            int_buffer_policy=int_buffer_policy,
        )

        post_agg_hashes = [state_dict_sha256(cs) for cs in client_states]
        unmutated = (pre_agg_hashes == post_agg_hashes) and (state_dict_sha256(global_state) == pre_prev_hash)
        if not unmutated:
            raise RuntimeError(f"Round {r}: source client or previous global state mutated during aggregation!")
        all_rounds_unmutated = all_rounds_unmutated and unmutated

        round_global_hash_after = state_dict_sha256(new_global_state)
        global_l2_delta = _state_l2_delta(global_state, new_global_state)
        changed = round_global_hash_after != round_global_hash_before
        all_rounds_weights_changed = all_rounds_weights_changed and changed
        global_state = new_global_state

        del client_states
        gc.collect()

        global_model.load_state_dict(global_state, strict=True)
        global_model.to(device)
        val_metrics = evaluate_model_memmap(
            global_model,
            X_global_val,
            y_global_val,
            class_names=class_names,
            device=device,
            batch_size=eval_batch_size,
        )
        global_model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        total_local_train_s += round_local_s
        total_agg_s += agg_meta["aggregation_runtime_seconds"]
        round_total_s = round(time.perf_counter() - round_t0, 2)

        is_best = float(val_metrics["macro_f1"]) > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_round = r
            best_global_state = clone_state_dict_cpu(global_state)
            best_global_val_metrics = val_metrics

        round_ckpt_path = save_dir / f"round_{r:02d}_global.pt"
        save_checkpoint(
            round_ckpt_path,
            global_model,
            class_names=class_names,
            feature_columns=feature_columns,
            epoch=r,
            metrics=val_metrics,
            extra={
                "algorithm": "fedguard_class_aware",
                "round": r,
                "alpha": float(alpha),
                "global_hash": round_global_hash_after,
            },
        )

        if verbose:
            print(
                f"  --> [Global Val R{r}] loss={val_metrics['loss']:.4f} "
                f"acc={val_metrics['accuracy']:.4f} macro_f1={val_metrics['macro_f1']:.4f} "
                f"weighted_f1={val_metrics['weighted_f1']:.4f} delta={global_l2_delta:.4f} "
                f"({round_total_s:.1f}s){' *best*' if is_best else ''}"
            )

        rounds_log.append(
            {
                "round": r,
                "global_hash_before": round_global_hash_before,
                "global_hash_after": round_global_hash_after,
                "global_weights_changed": changed,
                "global_l2_delta": global_l2_delta,
                "all_clients_init_matched_global": round_init_ok,
                "client_states_unmutated": unmutated,
                "aggregation": agg_meta,
                "global_val_metrics": val_metrics,
                "round_local_train_seconds": round(round_local_s, 2),
                "round_total_seconds": round_total_s,
                "checkpoint_path": str(round_ckpt_path),
                "is_best_val_round": is_best,
                "clients": client_records,
            }
        )

    final_ckpt_path = save_dir / "final_global.pt"
    global_model.load_state_dict(global_state, strict=True)
    save_checkpoint(
        final_ckpt_path,
        global_model,
        class_names=class_names,
        feature_columns=feature_columns,
        epoch=num_rounds,
        metrics=rounds_log[-1]["global_val_metrics"],
        extra={"algorithm": "fedguard_class_aware", "selected_from": "final_round", "round": num_rounds, "alpha": float(alpha)},
    )

    best_ckpt_path = save_dir / "best_global.pt"
    assert best_global_state is not None and best_global_val_metrics is not None
    global_model.load_state_dict(best_global_state, strict=True)
    save_checkpoint(
        best_ckpt_path,
        global_model,
        class_names=class_names,
        feature_columns=feature_columns,
        epoch=best_round,
        metrics=best_global_val_metrics,
        extra={
            "algorithm": "fedguard_class_aware",
            "selected_from": "best_global_val_macro_f1",
            "round": best_round,
            "alpha": float(alpha),
        },
    )

    test_metrics: dict[str, Any] | None = None
    if X_global_test is not None and y_global_test is not None:
        global_model.to(device)
        test_metrics = evaluate_model_memmap(
            global_model,
            X_global_test,
            y_global_test,
            class_names=class_names,
            device=device,
            batch_size=eval_batch_size,
        )
        global_model.cpu()
        if verbose:
            print(
                f"\n[FedGuard | ONE-TIME GLOBAL TEST (best_round={best_round})] "
                f"loss={test_metrics['loss']:.4f} acc={test_metrics['accuracy']:.4f} "
                f"macro_f1={test_metrics['macro_f1']:.4f} weighted_f1={test_metrics['weighted_f1']:.4f}"
            )

    total_runtime_s = round(time.perf_counter() - t_exp_start, 2)
    hw_final = get_hardware_snapshot(device)
    hw_final["peak_process_rss_mb"] = round(max(peak_rss_mb, hw_final["process_rss_mb"]), 2)

    all_class_weights_valid = all(
        (abs(d["weight_sum"] - 1.0) < 1e-9 or d["retained_previous_global"])
        for rl in rounds_log
        for d in rl["aggregation"]["per_class"].values()
    )

    return {
        "algorithm": "fedguard_class_aware",
        "alpha": float(alpha),
        "num_clients": len(train_views),
        "num_rounds": int(num_rounds),
        "local_epochs": int(local_epochs),
        "batch_size": int(batch_size),
        "optimizer": optimizer_name,
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "device": str(device),
        "int_buffer_policy": int_buffer_policy,
        "init_global_hash": init_global_hash,
        "init_checkpoint_path": str(init_ckpt_path),
        "final_checkpoint_path": str(final_ckpt_path),
        "best_checkpoint_path": str(best_ckpt_path),
        "best_val_round": int(best_round),
        "best_global_val_metrics": best_global_val_metrics,
        "final_global_val_metrics": rounds_log[-1]["global_val_metrics"],
        "global_test_metrics_best_val_ckpt": test_metrics,
        "integrity": {
            "all_rounds_init_verified": all_rounds_init_verified,
            "all_rounds_weights_changed": all_rounds_weights_changed,
            "all_rounds_client_states_unmutated": all_rounds_unmutated,
            "all_shared_weights_sum_to_one": all(abs(rl["aggregation"]["shared_weight_sum"] - 1.0) < 1e-9 for rl in rounds_log),
            "all_class_weights_valid": all_class_weights_valid,
            "int_buffer_policy": int_buffer_policy,
            "bn_buffer_note": rounds_log[0]["aggregation"]["bn_buffer_note"],
        },
        "resource_usage": {
            "total_experiment_runtime_seconds": total_runtime_s,
            "total_local_training_seconds": round(total_local_train_s, 2),
            "total_aggregation_seconds": round(total_agg_s, 4),
            "peak_process_rss_mb": hw_final["peak_process_rss_mb"],
            "peak_gpu_allocated_mb": round(max(peak_gpu_alloc_mb, hw_final["gpu_peak_allocated_mb"]), 2),
            "peak_gpu_reserved_mb": round(max(peak_gpu_res_mb, hw_final["gpu_peak_reserved_mb"]), 2),
            "system_total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "system_available_ram_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        },
        "rounds": rounds_log,
    }
