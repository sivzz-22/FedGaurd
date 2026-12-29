"""Phase 4 CLI entrypoint: smoke checks, dev_100k 1D CNN baseline training, and reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.cnn1d import build_model_from_config, load_checkpoint
from src.training.local_trainer import (
    evaluate_model_memmap,
    get_hardware_snapshot,
    resolve_device,
    run_smoke_checks,
    set_deterministic_seed,
    train_local_model,
)


def _save_plots(
    history: list[dict[str, Any]],
    cm: np.ndarray,
    class_names: list[str],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    saved: list[str] = []

    # 1) Train vs Validation Loss
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss", color="#2E86AB")
    if "val_loss" in history[0]:
        ax.plot(epochs, [h["val_loss"] for h in history], marker="s", label="Validation Loss", color="#E63946")
    ax.set_title("Phase 4 (dev_100k) — Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    p_loss = figures_dir / "phase4_loss_curve_dev100k.png"
    fig.savefig(p_loss, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p_loss.relative_to(ROOT)).replace("\\", "/"))

    # 2) Train vs Validation Accuracy & Macro-F1
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, [h["train_accuracy"] for h in history], marker="o", label="Train Accuracy", color="#2E86AB")
    if "val_accuracy" in history[0]:
        ax.plot(epochs, [h["val_accuracy"] for h in history], marker="s", label="Val Accuracy", color="#2A9D8F")
        ax.plot(epochs, [h["val_macro_f1"] for h in history], marker="^", label="Val Macro-F1", color="#F4A261")
    ax.set_title("Phase 4 (dev_100k) — Accuracy & Macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    p_acc = figures_dir / "phase4_accuracy_curve_dev100k.png"
    fig.savefig(p_acc, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p_acc.relative_to(ROOT)).replace("\\", "/"))

    # 3) Confusion matrix (counts + row-normalized %)
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums * 100.0
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Phase 4 (dev_100k Val) — Confusion Matrix (% Recall per Row)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val_pct = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_col = "white" if val_pct > 55 else "black"
            ax.text(j, i, f"{val_pct:.1f}%\n({cnt})", ha="center", va="center", color=txt_col, fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.82, label="Row-Normalized Recall (%)")
    fig.tight_layout()
    p_cm = figures_dir / "phase4_confusion_matrix_dev100k.png"
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p_cm.relative_to(ROOT)).replace("\\", "/"))

    return saved


def _write_architecture_doc(
    model_cfg: dict[str, Any],
    param_counts: dict[str, int],
    feature_columns: list[str],
    class_names: list[str],
    ckpt_size_kb: float,
    out_path: Path,
) -> None:
    lines = [
        "# FedGuard — Phase 4 Lightweight 1D CNN Architecture",
        "",
        "## 1. Architecture Summary",
        "",
        "- **Model class**: `FedGuardCNN1D` (`src/models/cnn1d.py`)",
        f"- **Input**: `{model_cfg['num_features']}` preprocessed numerical features → reshaped to `[B, 1, {model_cfg['num_features']}]`",
        f"- **Conv channels**: `{model_cfg['conv_channels']}` (`kernel_size={model_cfg['kernel_size']}`, `padding=1`, `bias=False` before BatchNorm)",
        f"- **Adaptive pooling**: `AdaptiveAvgPool1d(output_size={model_cfg['adaptive_pool_output_size']})`",
        f"- **Projection layer**: `Linear({model_cfg['conv_channels'][-1] * model_cfg['adaptive_pool_output_size']}, {model_cfg['fc_hidden_dim']}) → ReLU → Dropout({model_cfg['dropout']})`",
        f"- **Separate classification head**: `classifier = Linear({model_cfg['fc_hidden_dim']}, {model_cfg['num_classes']})` → raw 7-class logits `[B, 7]`",
        "",
        "### Layer-by-Layer Tensor Shapes",
        "",
        "| Stage | Layer | Output Shape |",
        "|---|---|---|",
        f"| Input | Flow vector | `[B, {model_cfg['num_features']}]` |",
        f"| Reshape | `unsqueeze(1)` | `[B, 1, {model_cfg['num_features']}]` |",
        f"| Block 1 | `Conv1d(1→{model_cfg['conv_channels'][0]}, k=3, p=1) + BN + ReLU + MaxPool1d(2)` | `[B, {model_cfg['conv_channels'][0]}, 34]` |",
        f"| Block 2 | `Conv1d({model_cfg['conv_channels'][0]}→{model_cfg['conv_channels'][1]}, k=3, p=1) + BN + ReLU + MaxPool1d(2)` | `[B, {model_cfg['conv_channels'][1]}, 17]` |",
        f"| Block 3 | `Conv1d({model_cfg['conv_channels'][1]}→{model_cfg['conv_channels'][2]}, k=3, p=1) + BN + ReLU + AdaptiveAvgPool1d({model_cfg['adaptive_pool_output_size']})` | `[B, {model_cfg['conv_channels'][2]}, {model_cfg['adaptive_pool_output_size']}]` |",
        f"| Embed | `Flatten + Linear(→{model_cfg['fc_hidden_dim']}) + ReLU + Dropout({model_cfg['dropout']})` | `[B, {model_cfg['fc_hidden_dim']}]` |",
        f"| Head | `classifier = Linear({model_cfg['fc_hidden_dim']}→{model_cfg['num_classes']})` | `[B, {model_cfg['num_classes']}]` |",
        "",
        "## 2. Parameter Count & Checkpoint Footprint",
        "",
        f"- **Total parameters**: `{param_counts['total']:,}`",
        f"- **Trainable parameters**: `{param_counts['trainable']:,}`",
        f"- **Shared feature extractor**: `{param_counts['feature_extractor']:,}`",
        f"- **Separate classifier head**: `{param_counts['classifier_head']:,}`",
        f"- **Checkpoint file size**: `{ckpt_size_kb:.2f} KiB`",
        "",
        "## 3. Why 1D CNN for Tabular Network-Flow Features?",
        "",
        "In CICIDS2017 (`MachineLearningCSV`), related statistical flow descriptors are grouped consecutively in the column order (e.g., forward/backward packet length stats `Max/Min/Mean/Std`, flow/fwd/bwd inter-arrival times `Total/Mean/Std/Max/Min`, TCP flag counts, bulk/subflow metrics, and active/idle durations). Applying `Conv1d` with `kernel_size=3` lets the network extract local cross-feature patterns within these correlated groups using far fewer parameters and lower VRAM/communication cost than a wide MLP.",
        "",
        "> **Caveat**: Tabular feature order is not a true physical 1D signal across *distant* column groups; convolutions only capture local adjacency. The shared feature extractor + isolated linear head keeps the model compact and ready for later parameter-level experiments.",
        "",
        "## 4. Exact Class Ordering",
        "",
        ", ".join(f"`{i}: {c}`" for i, c in enumerate(class_names)),
        "",
        "## 5. Exact Input Feature Order (69 Features)",
        "",
        "| Index | Feature Name |",
        "|---:|---|",
    ]
    for i, col in enumerate(feature_columns):
        lines.append(f"| {i} | `{col}` |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    artifacts_dir = ROOT / cfg["paths"]["artifacts_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_data_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    figures_dir = ROOT / "reports" / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset_source = str(tcfg["dataset_source"])
    if dataset_source == "full":
        data_dir = processed_dir
    else:
        data_dir = processed_dir / "subsets" / dataset_source

    feature_list: list[str] = json.loads((artifacts_dir / "feature_list.json").read_text(encoding="utf-8"))
    label_map = json.loads((artifacts_dir / "label_mapping.json").read_text(encoding="utf-8"))
    class_names: list[str] = list(label_map["final_classes"])

    assert len(feature_list) == int(mcfg["num_features"]), "Feature count mismatch with config.yaml"
    assert len(class_names) == int(mcfg["num_classes"]), "Class count mismatch with config.yaml"

    device = resolve_device(str(tcfg["device"]))
    seed = int(tcfg["seed"])
    set_deterministic_seed(seed)

    # Load data strictly via memory-mapped arrays (no full RAM/VRAM copy)
    X_train = np.load(data_dir / "X_train.npy", mmap_mode="r")
    y_train = np.load(data_dir / "y_train.npy", mmap_mode="r")
    X_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
    y_val = np.load(data_dir / "y_val.npy", mmap_mode="r")
    X_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(data_dir / "y_test.npy", mmap_mode="r")

    model = build_model_from_config(mcfg)
    param_counts = model.count_parameters()
    hw_before = get_hardware_snapshot(device)
    print(f"[Phase 4] Device: {device} | Dataset: {dataset_source} | Params: {param_counts['total']:,}")
    print(f"[Phase 4] Hardware before training: {hw_before}")

    # Smoke tests on CPU and CUDA (if available) BEFORE training
    smoke_results: dict[str, Any] = {
        "cpu": run_smoke_checks(model, X_train, y_train, len(feature_list), len(class_names), batch_size=int(tcfg["batch_size"]), device=torch.device("cpu"))
    }
    if torch.cuda.is_available():
        smoke_results["cuda"] = run_smoke_checks(
            model, X_train, y_train, len(feature_list), len(class_names), batch_size=int(tcfg["batch_size"]), device=torch.device("cuda")
        )
    print(f"[Phase 4] Smoke checks passed: {smoke_results}")

    ckpt_path = ROOT / str(tcfg["checkpoint_path"])
    train_result = train_local_model(
        model=model,
        X_train_mmap=X_train,
        y_train_mmap=y_train,
        X_val_mmap=X_val,
        y_val_mmap=y_val,
        class_names=class_names,
        feature_columns=feature_list,
        device=device,
        epochs=int(tcfg["epochs"]),
        batch_size=int(tcfg["batch_size"]),
        eval_batch_size=int(tcfg["eval_batch_size"]),
        optimizer_name=str(tcfg["optimizer"]),
        learning_rate=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
        early_stopping_patience=int(tcfg["early_stopping_patience"]),
        early_stopping_metric=str(tcfg["early_stopping_metric"]),
        min_delta=float(tcfg["min_delta"]),
        seed=seed,
        checkpoint_path=ckpt_path,
        verbose=True,
    )

    # Reload best checkpoint from disk to verify checkpoint integrity & prediction consistency
    reloaded_model, ckpt_meta = load_checkpoint(ckpt_path, device=device)
    val_metrics_reloaded = evaluate_model_memmap(
        reloaded_model, X_val, y_val, class_names, device, batch_size=int(tcfg["eval_batch_size"])
    )
    # One-time held-out evaluation on dev_100k test split (NOT used for early stopping/tuning)
    test_metrics_dev = evaluate_model_memmap(
        reloaded_model, X_test, y_test, class_names, device, batch_size=int(tcfg["eval_batch_size"])
    )

    # Small-batch prediction consistency check
    sample_x = torch.from_numpy(np.asarray(X_val[:16], dtype=np.float32)).to(device)
    with torch.no_grad():
        preds_live = model(sample_x)
        preds_reloaded = reloaded_model(sample_x)
    max_reload_diff = float((preds_live - preds_reloaded).abs().max().item())
    assert max_reload_diff < 1e-6, f"Reload prediction mismatch: {max_reload_diff}"

    ckpt_size_kb = round(ckpt_path.stat().st_size / 1024.0, 2)
    saved_figs = _save_plots(
        train_result["history"],
        np.asarray(val_metrics_reloaded["confusion_matrix"], dtype=np.int64),
        class_names,
        figures_dir,
    )

    _write_architecture_doc(
        model_cfg=model.config,
        param_counts=param_counts,
        feature_columns=feature_list,
        class_names=class_names,
        ckpt_size_kb=ckpt_size_kb,
        out_path=reports_dir / "phase4_cnn_architecture.md",
    )

    metrics_payload = {
        "note": "Development baseline on dev_100k subset ONLY. Not final full-dataset performance.",
        "dataset_source": dataset_source,
        "loss_function": "CrossEntropyLoss (unweighted baseline)",
        "model_config": model.config,
        "parameter_counts": param_counts,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_size_kb": ckpt_size_kb,
        "training_config": dict(tcfg),
        "smoke_checks": smoke_results,
        "reload_consistency_max_abs_diff": max_reload_diff,
        "best_epoch": train_result["best_epoch"],
        "epochs_completed": train_result["epochs_completed"],
        "training_runtime_seconds": train_result["training_runtime_seconds"],
        "classifier_weight_update_norm": train_result["classifier_weight_update_norm"],
        "hardware_before": hw_before,
        "hardware_after": train_result["hardware"],
        "history": train_result["history"],
        "validation_metrics_best_ckpt": val_metrics_reloaded,
        "dev_test_metrics_best_ckpt": test_metrics_dev,
        "figures": saved_figs,
    }
    (reports_dir / "phase4_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Identify minority / weak classes explicitly from validation metrics
    weak_classes = [
        (cname, data["f1"], data["recall"], data["support"])
        for cname, data in val_metrics_reloaded["per_class"].items()
        if data["f1"] < 0.85
    ]

    md_lines = [
        "# FedGuard — Phase 4 Training & Evaluation Report (`dev_100k` Baseline)",
        "",
        "> **Scope Note**: Trained on the balanced-minority **`dev_100k` development subset only** using unweighted `CrossEntropyLoss`. These metrics validate the 1D CNN pipeline and are **not** final full-dataset performance claims.",
        "",
        "## 1. Run Summary",
        "",
        f"- **Device**: `{device}` ({hw_before.get('gpu_name') or 'CPU'})",
        f"- **Dataset**: `{dataset_source}` (train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,})",
        f"- **Batch size**: `{tcfg['batch_size']}` | **Optimizer**: `{tcfg['optimizer']}` (lr=`{tcfg['learning_rate']}`, wd=`{tcfg['weight_decay']}`)",
        f"- **Epochs completed**: `{train_result['epochs_completed']}` / `{tcfg['epochs']}` | **Best epoch**: `{train_result['best_epoch']}` (monitored: `{tcfg['early_stopping_metric']}`)",
        f"- **Training runtime**: `{train_result['training_runtime_seconds']:.2f} s`",
        f"- **Parameters**: `{param_counts['total']:,}` (FE: `{param_counts['feature_extractor']:,}`, Head: `{param_counts['classifier_head']:,}`)",
        f"- **Checkpoint**: `{metrics_payload['checkpoint_path']}` (`{ckpt_size_kb:.2f} KiB`)",
        f"- **Reload consistency max |diff|**: `{max_reload_diff:.2e}`",
        "",
        "## 2. Overall Metrics (Best Validation Checkpoint)",
        "",
        "| Split | Loss | Accuracy | Precision (Macro) | Recall (Macro) | Macro-F1 | Weighted-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Validation (`dev_100k`)** | {val_metrics_reloaded['loss']:.4f} | {val_metrics_reloaded['accuracy']:.4f} | {val_metrics_reloaded['precision_macro']:.4f} | {val_metrics_reloaded['recall_macro']:.4f} | {val_metrics_reloaded['macro_f1']:.4f} | {val_metrics_reloaded['weighted_f1']:.4f} |",
        f"| Held-out Test (`dev_100k`, single pass) | {test_metrics_dev['loss']:.4f} | {test_metrics_dev['accuracy']:.4f} | {test_metrics_dev['precision_macro']:.4f} | {test_metrics_dev['recall_macro']:.4f} | {test_metrics_dev['macro_f1']:.4f} | {test_metrics_dev['weighted_f1']:.4f} |",
        "",
        "## 3. Per-Class Metrics (Validation Set)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for cname in class_names:
        m = val_metrics_reloaded["per_class"][cname]
        md_lines.append(f"| `{cname}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']:,} |")

    md_lines.extend(
        [
            "",
            "### Minority / Harder Classes Observation",
            "",
        ]
    )
    if weak_classes:
        for cname, f1v, rec, sup in weak_classes:
            md_lines.append(f"- `{cname}` (support={sup:,}): F1=`{f1v:.4f}`, Recall=`{rec:.4f}`")
    else:
        md_lines.append("- All 7 classes achieved validation F1 >= 0.85 on `dev_100k`.")

    md_lines.extend(
        [
            "",
            "## 4. Confusion Matrix (Validation Set)",
            "",
            "| True \\ Pred | " + " | ".join(class_names) + " |",
            "|---|" + "---:|" * len(class_names),
        ]
    )
    cm = val_metrics_reloaded["confusion_matrix"]
    for i, cname in enumerate(class_names):
        md_lines.append(f"| **`{cname}`** | " + " | ".join(str(v) for v in cm[i]) + " |")

    md_lines.extend(
        [
            "",
            "## 5. Hardware & Memory Usage",
            "",
            f"- **Peak process RSS**: `{train_result['hardware']['peak_process_rss_mb']:.2f} MiB`",
            f"- **System RAM total / available**: `{train_result['hardware']['system_total_ram_gb']:.2f} GiB` / `{train_result['hardware']['system_available_ram_gb']:.2f} GiB`",
            f"- **GPU VRAM total / free (before)**: `{hw_before['gpu_total_vram_mb']:.2f} MiB` / `{hw_before['gpu_free_vram_mb']:.2f} MiB`",
            f"- **GPU peak allocated / reserved**: `{train_result['hardware']['gpu_peak_allocated_mb']:.2f} MiB` / `{train_result['hardware']['gpu_peak_reserved_mb']:.2f} MiB`",
            "",
            "## 6. Generated Figures",
            "",
        ]
    )
    for f in saved_figs:
        md_lines.append(f"- `{f}`")

    (reports_dir / "phase4_training_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Phase 4] Complete! Val Macro-F1={val_metrics_reloaded['macro_f1']:.4f}, Test Macro-F1={test_metrics_dev['macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
