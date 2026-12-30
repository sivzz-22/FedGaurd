"""Phase 6: Standard sample-count-weighted Federated Averaging (FedAvg) baseline.

Implements:
    p_k = n_k / sum_j(n_j)
    w_global = sum_k(p_k * w_k)

BatchNorm policy (explicitly documented):
  - Floating-point parameters and floating-point buffers (e.g., running_mean,
    running_var) are aggregated with the exact same sample-count weights p_k
    in float64 precision, then cast back to each tensor's original dtype.
    Note: averaging BatchNorm running statistics is an approximation and is NOT
    mathematically equivalent to recomputing global dataset statistics.
  - Integer buffers (e.g., num_batches_tracked) are NOT averaged in float; they
    are aggregated using a deterministic integer policy ('max' by default).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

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


def compute_sample_weights(client_sample_counts: list[int]) -> np.ndarray:
    """Return validated float64 FedAvg weights summing to 1.0."""
    if not client_sample_counts:
        raise ValueError("client_sample_counts cannot be empty.")
    counts = np.asarray(client_sample_counts, dtype=np.float64)
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(f"Invalid client sample counts: {client_sample_counts}")
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError(f"Total client sample count must be > 0, got {client_sample_counts}")
    weights = counts / total
    if not np.isclose(weights.sum(), 1.0, atol=1e-12):
        raise RuntimeError(f"FedAvg weights failed normalization check: sum={weights.sum()}")
    return weights


def aggregate_fedavg(
    client_states: list[dict[str, torch.Tensor]],
    client_sample_counts: list[int],
    int_buffer_policy: str = "max",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Aggregate client state_dicts via standard sample-count-weighted FedAvg.

    Never mutates any input client state_dict; returns a brand-new CPU state_dict
    and structured aggregation metadata.
    """
    if len(client_states) == 0:
        raise ValueError("client_states cannot be empty.")
    if len(client_states) != len(client_sample_counts):
        raise ValueError(
            f"Length mismatch: {len(client_states)} states vs {len(client_sample_counts)} sample counts."
        )
    if int_buffer_policy != "max":
        raise ValueError(f"Unsupported int_buffer_policy: {int_buffer_policy!r} (expected 'max').")

    t0 = time.perf_counter()
    weights = compute_sample_weights(client_sample_counts)
    ref_state = client_states[0]
    ref_keys = list(ref_state.keys())

    # Validate strict schema compatibility and finiteness across all clients before aggregating
    for cid, cstate in enumerate(client_states):
        if list(cstate.keys()) != ref_keys:
            raise ValueError(f"Client {cid} state_dict keys/order mismatch with client 0.")
        for k in ref_keys:
            t = cstate[k]
            if tuple(t.shape) != tuple(ref_state[k].shape):
                raise ValueError(f"Client {cid} shape mismatch for {k!r}: {tuple(t.shape)} != {tuple(ref_state[k].shape)}")
            if t.dtype != ref_state[k].dtype:
                raise ValueError(f"Client {cid} dtype mismatch for {k!r}: {t.dtype} != {ref_state[k].dtype}")
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise ValueError(f"Client {cid} has non-finite values in tensor {k!r}")

    aggregated: dict[str, torch.Tensor] = {}
    float_keys: list[str] = []
    int_keys: list[str] = []

    for k in ref_keys:
        ref_t = ref_state[k]
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float64)
            for cid, cstate in enumerate(client_states):
                w_k = float(weights[cid])
                if w_k > 0.0:
                    acc.add_(cstate[k].detach().cpu().to(dtype=torch.float64), alpha=w_k)
            out_t = acc.to(dtype=ref_t.dtype)
            if not torch.isfinite(out_t).all():
                raise RuntimeError(f"Non-finite value produced during FedAvg aggregation for {k!r}")
            aggregated[k] = out_t
            float_keys.append(k)
        else:
            # Explicit deterministic integer buffer handling (e.g., BatchNorm num_batches_tracked)
            stacked = torch.stack([cs[k].detach().cpu() for cs in client_states], dim=0)
            out_t = torch.max(stacked, dim=0).values.to(dtype=ref_t.dtype)
            aggregated[k] = out_t
            int_keys.append(k)

    check_state_dict_finite(aggregated)
    agg_time_s = round(time.perf_counter() - t0, 4)

    meta: dict[str, Any] = {
        "algorithm": "fedavg",
        "num_clients": len(client_states),
        "sample_counts": [int(n) for n in client_sample_counts],
        "total_samples": int(sum(client_sample_counts)),
        "weights": [round(float(w), 10) for w in weights],
        "weight_sum": round(float(weights.sum()), 12),
        "num_float_tensors_aggregated": len(float_keys),
        "num_int_buffers_aggregated": len(int_keys),
        "int_buffer_keys": int_keys,
        "int_buffer_policy": int_buffer_policy,
        "bn_buffer_note": (
            "Floating-point BatchNorm buffers (running_mean, running_var) are weighted-averaged "
            "using p_k (an approximation, not equivalent to global recomputation); integer "
            "num_batches_tracked buffers use deterministic elementwise max."
        ),
        "aggregation_runtime_seconds": agg_time_s,
    }
    return aggregated, meta


def _state_l2_delta(state_a: dict[str, torch.Tensor], state_b: dict[str, torch.Tensor]) -> float:
    sq = 0.0
    for k in state_a.keys():
        if state_a[k].is_floating_point():
            d = state_b[k].detach().cpu().float() - state_a[k].detach().cpu().float()
            sq += float((d * d).sum().item())
    return round(float(sq**0.5), 6)


def run_fedavg_experiment(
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
    """Run sequential multi-round FedAvg with full client participation."""
    if len(train_views) != len(val_views) or len(train_views) == 0:
        raise ValueError("train_views and val_views must be non-empty and equal length.")
    save_dir.mkdir(parents=True, exist_ok=True)
    t_exp_start = time.perf_counter()

    # Initialize global model once deterministically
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
        extra={"algorithm": "fedavg", "alpha": float(alpha), "global_hash": init_global_hash},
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
    all_rounds_finite = True

    for r in range(1, num_rounds + 1):
        round_t0 = time.perf_counter()
        round_global_hash_before = state_dict_sha256(global_state)
        round_seed = seed + r * 1000
        if verbose:
            print(f"\n[FedAvg | Round {r}/{num_rounds}] global_hash={round_global_hash_before[:16]}...")

        client_states: list[dict[str, torch.Tensor]] = []
        client_counts: list[int] = []
        client_records: list[dict[str, Any]] = []
        round_local_s = 0.0

        for cid, (tv, vv) in enumerate(zip(train_views, val_views)):
            # Fresh model & optimizer inside train_single_client; NEVER mutates global_state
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
                checkpoint_path=None,  # Keep disk lean during multi-round runs
                verbose=verbose,
            )
            client_states.append(c_state)
            client_counts.append(int(len(tv)))
            client_records.append(c_rec)
            round_local_s += c_rec["runtime_seconds"]
            peak_rss_mb = max(peak_rss_mb, c_rec["hardware"]["peak_process_rss_mb"])
            peak_gpu_alloc_mb = max(peak_gpu_alloc_mb, c_rec["hardware"]["gpu_peak_allocated_mb"])
            peak_gpu_res_mb = max(peak_gpu_res_mb, c_rec["hardware"]["gpu_peak_reserved_mb"])

        round_init_ok = all(rec["initial_weight_hash"] == round_global_hash_before for rec in client_records)
        all_rounds_init_verified = all_rounds_init_verified and round_init_ok

        # Snapshot client hashes before aggregation to prove aggregation never mutates client states
        pre_agg_client_hashes = [state_dict_sha256(cs) for cs in client_states]
        new_global_state, agg_meta = aggregate_fedavg(
            client_states=client_states,
            client_sample_counts=client_counts,
            int_buffer_policy=int_buffer_policy,
        )
        post_agg_client_hashes = [state_dict_sha256(cs) for cs in client_states]
        client_states_unmutated = pre_agg_client_hashes == post_agg_client_hashes
        if not client_states_unmutated:
            raise RuntimeError(f"Round {r}: source client state_dict mutated during aggregation!")

        round_global_hash_after = state_dict_sha256(new_global_state)
        global_l2_delta = _state_l2_delta(global_state, new_global_state)
        changed = round_global_hash_after != round_global_hash_before
        all_rounds_weights_changed = all_rounds_weights_changed and changed
        global_state = new_global_state

        # Free client states immediately after aggregation to keep RAM low
        del client_states
        gc.collect()

        # Load updated global model and evaluate on COMPLETE global validation set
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
                "algorithm": "fedavg",
                "round": r,
                "alpha": float(alpha),
                "global_hash": round_global_hash_after,
                "agg_weights": agg_meta["weights"],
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
                "client_states_unmutated": client_states_unmutated,
                "aggregation": agg_meta,
                "global_val_metrics": val_metrics,
                "round_local_train_seconds": round(round_local_s, 2),
                "round_total_seconds": round_total_s,
                "checkpoint_path": str(round_ckpt_path),
                "is_best_val_round": is_best,
                "clients": client_records,
            }
        )

    # Save final round checkpoint & best validation checkpoint explicitly
    final_ckpt_path = save_dir / "final_global.pt"
    global_model.load_state_dict(global_state, strict=True)
    save_checkpoint(
        final_ckpt_path,
        global_model,
        class_names=class_names,
        feature_columns=feature_columns,
        epoch=num_rounds,
        metrics=rounds_log[-1]["global_val_metrics"],
        extra={"algorithm": "fedavg", "selected_from": "final_round", "round": num_rounds, "alpha": float(alpha)},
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
        extra={"algorithm": "fedavg", "selected_from": "best_global_val_macro_f1", "round": best_round, "alpha": float(alpha)},
    )

    # Single held-out global TEST evaluation on the selected best validation checkpoint ONLY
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
                f"\n[FedAvg | ONE-TIME GLOBAL TEST (best_round={best_round})] "
                f"loss={test_metrics['loss']:.4f} acc={test_metrics['accuracy']:.4f} "
                f"macro_f1={test_metrics['macro_f1']:.4f} weighted_f1={test_metrics['weighted_f1']:.4f}"
            )

    total_runtime_s = round(time.perf_counter() - t_exp_start, 2)
    hw_final = get_hardware_snapshot(device)
    hw_final["peak_process_rss_mb"] = round(max(peak_rss_mb, hw_final["process_rss_mb"]), 2)

    return {
        "algorithm": "fedavg",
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
            "all_rounds_client_states_unmutated": all(rl["client_states_unmutated"] for rl in rounds_log),
            "all_rounds_finite": all_rounds_finite,
            "all_weights_sum_to_one": all(abs(rl["aggregation"]["weight_sum"] - 1.0) < 1e-9 for rl in rounds_log),
            "sample_weights_used": rounds_log[0]["aggregation"]["weights"],
            "sample_counts_used": rounds_log[0]["aggregation"]["sample_counts"],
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
