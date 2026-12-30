"""Phase 6 CLI entrypoint: Standard FedAvg baseline runner, evaluation, and reports."""

from __future__ import annotations

import argparse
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

from run_client_training import _load_or_create_views
from src.federated.fedavg import run_fedavg_experiment
from src.models.cnn1d import load_checkpoint
from src.training.local_trainer import evaluate_model_memmap, resolve_device


def _rel_paths(result: dict[str, Any]) -> dict[str, Any]:
    out = dict(result)
    for k in ("init_checkpoint_path", "final_checkpoint_path", "best_checkpoint_path"):
        if k in out and out[k]:
            out[k] = Path(out[k]).relative_to(ROOT).as_posix()
    rounds = []
    for rl in result["rounds"]:
        r = dict(rl)
        if "checkpoint_path" in r and r["checkpoint_path"]:
            r["checkpoint_path"] = Path(r["checkpoint_path"]).relative_to(ROOT).as_posix()
        rounds.append(r)
    out["rounds"] = rounds
    return out


def _evaluate_phase5_clients_on_global(
    source: str,
    alpha: float,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: list[str],
    device: torch.device,
    eval_batch_size: int,
) -> list[dict[str, Any]]:
    """Evaluate existing Phase 5 independent client checkpoints on the SAME global val set."""
    p5_dir = ROOT / "models" / "phase5" / (f"alpha_{alpha}" if source == "full" else f"{source}_alpha_{alpha}")
    if not p5_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for cid in range(5):
        ckpt_path = p5_dir / f"client_{cid}.pt"
        if not ckpt_path.exists():
            continue
        m, _ = load_checkpoint(ckpt_path, device=device)
        vm = evaluate_model_memmap(m, X_val, y_val, class_names, device, batch_size=eval_batch_size)
        rows.append(
            {
                "client_id": cid,
                "accuracy": vm["accuracy"],
                "macro_f1": vm["macro_f1"],
                "weighted_f1": vm["weighted_f1"],
                "loss": vm["loss"],
                "per_class": vm["per_class"],
            }
        )
    return rows


def _save_phase6_plots(
    result: dict[str, Any],
    p5_global_eval: list[dict[str, Any]],
    p4_ref: dict[str, Any] | None,
    class_names: list[str],
    round_png: Path,
    cm_png: Path,
    per_class_png: Path,
) -> None:
    rounds = [r["round"] for r in result["rounds"]]
    val_loss = [r["global_val_metrics"]["loss"] for r in result["rounds"]]
    val_acc = [r["global_val_metrics"]["accuracy"] for r in result["rounds"]]
    val_mf1 = [r["global_val_metrics"]["macro_f1"] for r in result["rounds"]]
    val_wf1 = [r["global_val_metrics"]["weighted_f1"] for r in result["rounds"]]

    # 1) Round-by-round global validation curves
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axes[0].plot(rounds, val_loss, marker="o", color="#E63946", linewidth=2, label="Global Val Loss")
    axes[0].set_title(f"FedAvg Global Val Loss ({result['dataset_source']}, α={result['alpha']})")
    axes[0].set_xlabel("Communication Round")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(rounds)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(rounds, val_acc, marker="o", color="#2E86AB", linewidth=2, label="Val Accuracy")
    axes[1].plot(rounds, val_wf1, marker="s", color="#2A9D8F", linewidth=2, label="Val Weighted-F1")
    axes[1].plot(rounds, val_mf1, marker="^", color="#F4A261", linewidth=2, label="Val Macro-F1")
    if p4_ref is not None:
        axes[1].axhline(p4_ref["macro_f1"], color="#6C5CE7", linestyle="--", linewidth=1.4, label=f"Centralized Macro-F1 ({p4_ref['macro_f1']:.3f})")
    axes[1].set_title(f"FedAvg Global Val Scores (best round={result['best_val_round']})")
    axes[1].set_xlabel("Communication Round")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(rounds)
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(round_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Confusion matrix on global TEST set (best validation checkpoint, single pass)
    test_m = result["global_test_metrics_best_val_ckpt"] or result["best_global_val_metrics"]
    split_lbl = "Global Test (Best Val Ckpt)" if result["global_test_metrics_best_val_ckpt"] else "Global Val (Best Ckpt)"
    cm = np.asarray(test_m["confusion_matrix"], dtype=np.int64)
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"FedAvg {split_lbl} — Confusion Matrix ({result['dataset_source']}, α={result['alpha']})")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            pct = cm_norm[i, j]
            cnt = int(cm[i, j])
            ax.text(j, i, f"{pct:.1f}%\n({cnt:,})", ha="center", va="center", color="white" if pct > 55 else "black", fontsize=7.0)
    fig.colorbar(im, ax=ax, shrink=0.82, label="Row-Normalized Recall (%)")
    fig.tight_layout()
    fig.savefig(cm_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3) Per-class F1 comparison (apples-to-apples on same global val split)
    x = np.arange(len(class_names))
    series: list[tuple[str, list[float], str]] = []
    if p4_ref is not None:
        series.append(("Centralized CNN (Phase 4)", [p4_ref["per_class"][c]["f1"] for c in class_names], "#6C5CE7"))
    if p5_global_eval:
        mean_p5 = [float(np.mean([r["per_class"][c]["f1"] for r in p5_global_eval])) for c in class_names]
        best_p5 = [float(np.max([r["per_class"][c]["f1"] for r in p5_global_eval])) for c in class_names]
        series.append(("Phase 5 Clients (Mean F1)", mean_p5, "#F4A261"))
        series.append(("Phase 5 Clients (Best Single)", best_p5, "#94A3B8"))
    fedavg_f1 = [result["best_global_val_metrics"]["per_class"][c]["f1"] for c in class_names]
    series.append((f"FedAvg Best Val (R{result['best_val_round']})", fedavg_f1, "#2A9D8F"))

    n_s = len(series)
    w = 0.78 / max(1, n_s)
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    for i, (lbl, vals, col) in enumerate(series):
        offset = (i - (n_s - 1) / 2.0) * w
        ax.bar(x + offset, vals, width=w, label=lbl, color=col)
    ax.set_xticks(x, class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("F1 Score (Global Validation)")
    ax.set_title(f"Per-Class F1 Comparison on Global Val ({result['dataset_source']}, α={result['alpha']})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=min(4, n_s), loc="upper center", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(per_class_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    result: dict[str, Any],
    p5_global_eval: list[dict[str, Any]],
    p4_ref: dict[str, Any] | None,
    class_names: list[str],
    out_path: Path,
) -> None:
    best_vm = result["best_global_val_metrics"]
    tm = result["global_test_metrics_best_val_ckpt"]
    ru = result["resource_usage"]
    integ = result["integrity"]

    lines = [
        f"# FedGuard — Phase 6 Standard FedAvg Baseline Report (`{result['dataset_source']}`, α=`{result['alpha']}`)",
        "",
        "> **Scope**: Standard sample-count-weighted Federated Averaging (`FedAvg`) baseline with full 5-client participation. **No class-aware aggregation** is used in Phase 6. The global test set was evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.",
        "",
        "## 1. Configuration & Integrity Summary",
        "",
        f"- **Dataset source**: `{result['dataset_source']}` | **Alpha**: `{result['alpha']}` | **Clients**: `{result['num_clients']}`",
        f"- **Rounds**: `{result['num_rounds']}` | **Local epochs**: `{result['local_epochs']}` | **Batch size**: `{result['batch_size']}`",
        f"- **Optimizer**: `{result['optimizer']}` (`lr={result['learning_rate']}`, `wd={result['weight_decay']}`, fresh optimizer per client per round)",
        f"- **Seed**: `{result['seed']}` | **Device**: `{result['device']}`",
        f"- **Best validation round**: `R{result['best_val_round']}`",
        f"- **Initial global hash**: `{result['init_global_hash']}`",
        f"- **All rounds client init == global hash**: `{integ['all_rounds_init_verified']}`",
        f"- **All rounds global weights changed**: `{integ['all_rounds_weights_changed']}`",
        f"- **All rounds client states unmutated**: `{integ['all_rounds_client_states_unmutated']}`",
        f"- **All rounds weights sum to 1.0**: `{integ['all_weights_sum_to_one']}`",
        f"- **Sample counts used for `p_k`**: `{integ['sample_counts_used']}`",
        f"- **Normalized FedAvg weights `p_k`**: `{[round(w, 6) for w in integ['sample_weights_used']]}`",
        f"- **Checkpoints**: `{result['best_checkpoint_path']}` (best val), `{result['final_checkpoint_path']}` (final round)",
        "",
        "### BatchNorm Buffer Aggregation Policy",
        "",
        f"- {integ['bn_buffer_note']}",
        "",
        "## 2. Round-by-Round Global Validation Metrics",
        "",
        "| Round | Val Loss | Val Acc | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 | Global L2 Δ | Local Train (s) | Agg (s) | Best? |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rl in result["rounds"]:
        vm = rl["global_val_metrics"]
        lines.append(
            f"| R{rl['round']} | {vm['loss']:.4f} | {vm['accuracy']:.4f} | {vm['precision_macro']:.4f} | "
            f"{vm['recall_macro']:.4f} | {vm['macro_f1']:.4f} | {vm['weighted_f1']:.4f} | "
            f"{rl['global_l2_delta']:.4f} | {rl['round_local_train_seconds']:.1f} | "
            f"{rl['aggregation']['aggregation_runtime_seconds']:.4f} | {'Yes' if rl['is_best_val_round'] else ''} |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Checkpoint: Validation vs One-Time Global Test",
            "",
            "| Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| **Global Validation (R{result['best_val_round']})** | {best_vm['loss']:.4f} | {best_vm['accuracy']:.4f} | {best_vm['precision_macro']:.4f} | {best_vm['recall_macro']:.4f} | {best_vm['macro_f1']:.4f} | {best_vm['weighted_f1']:.4f} |",
        ]
    )
    if tm is not None:
        lines.append(
            f"| **Global Test (single pass, R{result['best_val_round']})** | {tm['loss']:.4f} | {tm['accuracy']:.4f} | {tm['precision_macro']:.4f} | {tm['recall_macro']:.4f} | {tm['macro_f1']:.4f} | {tm['weighted_f1']:.4f} |"
        )

    lines.extend(["", "## 4. Per-Class Metrics (Global Test — Selected Best-Val Checkpoint)", "", "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"])
    ref_m = tm if tm is not None else best_vm
    for cname in class_names:
        m = ref_m["per_class"][cname]
        lines.append(f"| `{cname}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']:,} |")

    lines.extend(["", "## 5. Confusion Matrix (Global Test — Selected Best-Val Checkpoint)", "", "| True \\ Pred | " + " | ".join(class_names) + " |", "|---|" + "---:|" * len(class_names)])
    cm = ref_m["confusion_matrix"]
    for i, cname in enumerate(class_names):
        lines.append(f"| **`{cname}`** | " + " | ".join(f"{v:,}" for v in cm[i]) + " |")

    lines.extend(["", "## 6. Apples-to-Apples Comparison on Same Global Validation Set", "", "| Model | Loss | Accuracy | Macro-F1 | Weighted-F1 | Notes |", "|---|---:|---:|---:|---:|---|"])
    if p4_ref is not None:
        lines.append(
            f"| Phase 4 Centralized CNN (`dev_100k`) | {p4_ref['loss']:.4f} | {p4_ref['accuracy']:.4f} | "
            f"{p4_ref['macro_f1']:.4f} | {p4_ref['weighted_f1']:.4f} | Same `dev_100k` val set |"
        )
    for row in p5_global_eval:
        lines.append(
            f"| Phase 5 Independent `client_{row['client_id']}` | {row['loss']:.4f} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['weighted_f1']:.4f} | Single local model (no FL) |"
        )
    lines.append(
        f"| **Phase 6 FedAvg (R{result['best_val_round']})** | {best_vm['loss']:.4f} | {best_vm['accuracy']:.4f} | "
        f"{best_vm['macro_f1']:.4f} | {best_vm['weighted_f1']:.4f} | 5-client sample-weighted |"
    )
    if p4_ref is None:
        lines.append("")
        lines.append("> **Note**: Phase 4 centralized CNN was trained on `dev_100k` (not `full`), so it is intentionally omitted from the `full` comparison table above. Full-dataset centralized CNN vs FedAvg vs FedGuard comparison will be executed fairly in Phase 8.")

    lines.extend(
        [
            "",
            "## 7. Resource Usage",
            "",
            f"- **Total experiment runtime**: `{ru['total_experiment_runtime_seconds']:.2f} s`",
            f"- **Total local training runtime**: `{ru['total_local_training_seconds']:.2f} s`",
            f"- **Total aggregation runtime**: `{ru['total_aggregation_seconds']:.4f} s`",
            f"- **Peak process RSS**: `{ru['peak_process_rss_mb']:.2f} MiB`",
            f"- **Peak GPU VRAM allocated / reserved**: `{ru['peak_gpu_allocated_mb']:.2f} MiB` / `{ru['peak_gpu_reserved_mb']:.2f} MiB`",
            "",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 Standard FedAvg baseline.")
    parser.add_argument("--source", default="dev_100k", choices=["dev_100k", "dev_300k", "full"])
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--report-prefix", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    fcfg = cfg["federated"]
    mcfg = cfg["model"]
    artifacts_dir = ROOT / cfg["paths"]["artifacts_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(args.alpha if args.alpha is not None else fcfg["default_alpha"])
    num_rounds = int(args.rounds if args.rounds is not None else fcfg["num_rounds"])
    local_epochs = int(args.local_epochs if args.local_epochs is not None else fcfg["local_epochs"])

    feature_list: list[str] = json.loads((artifacts_dir / "feature_list.json").read_text(encoding="utf-8"))
    label_map = json.loads((artifacts_dir / "label_mapping.json").read_text(encoding="utf-8"))
    class_names: list[str] = list(label_map["final_classes"])
    device = resolve_device(str(fcfg["device"]))

    train_views, val_views, data_dir = _load_or_create_views(args.source, alpha, cfg, len(class_names))
    X_global_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
    y_global_val = np.load(data_dir / "y_val.npy", mmap_mode="r")
    X_global_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_global_test = np.load(data_dir / "y_test.npy", mmap_mode="r")

    save_dir = ROOT / str(fcfg["save_root"]) / (f"alpha_{alpha}" if args.source == "full" else f"{args.source}_alpha_{alpha}")
    save_dir.mkdir(parents=True, exist_ok=True)
    # Save config snapshot with checkpoints for full reproducibility
    (save_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print(
        f"[Phase 6 FedAvg] source={args.source}, alpha={alpha}, rounds={num_rounds}, "
        f"local_epochs={local_epochs}, device={device}"
    )
    result = run_fedavg_experiment(
        model_cfg=mcfg,
        train_views=train_views,
        val_views=val_views,
        X_global_val=X_global_val,
        y_global_val=y_global_val,
        X_global_test=X_global_test,
        y_global_test=y_global_test,
        class_names=class_names,
        feature_columns=feature_list,
        alpha=alpha,
        device=device,
        save_dir=save_dir,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=int(fcfg["batch_size"]),
        eval_batch_size=int(fcfg["eval_batch_size"]),
        optimizer_name=str(fcfg["optimizer"]),
        learning_rate=float(fcfg["learning_rate"]),
        weight_decay=float(fcfg["weight_decay"]),
        seed=int(fcfg["seed"]),
        int_buffer_policy=str(fcfg.get("int_buffer_policy", "max")),
        verbose=True,
    )
    result["dataset_source"] = args.source
    result = _rel_paths(result)

    # Evaluate Phase 5 independent clients on the EXACT same global validation split
    p5_global_eval = _evaluate_phase5_clients_on_global(
        args.source, alpha, X_global_val, y_global_val, class_names, device, int(fcfg["eval_batch_size"])
    )
    result["phase5_clients_global_val_eval"] = p5_global_eval

    # Include Phase 4 centralized baseline ONLY when dataset_source == "dev_100k" (strict apples-to-apples)
    p4_ref: dict[str, Any] | None = None
    if args.source == "dev_100k" and (reports_dir / "phase4_metrics.json").exists():
        p4_ref = json.loads((reports_dir / "phase4_metrics.json").read_text(encoding="utf-8"))["validation_metrics_best_ckpt"]

    prefix = args.report_prefix or ("phase6" if args.source == "full" else f"phase6_{args.source}")
    _save_phase6_plots(
        result,
        p5_global_eval,
        p4_ref,
        class_names,
        round_png=reports_dir / f"{prefix}_round_metrics.png",
        cm_png=reports_dir / f"{prefix}_confusion_matrix.png",
        per_class_png=reports_dir / f"{prefix}_per_class_comparison.png",
    )

    if prefix == "phase6":
        (reports_dir / "phase6_fedavg_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (reports_dir / "phase6_resource_usage.json").write_text(json.dumps(result["resource_usage"], indent=2), encoding="utf-8")
        (reports_dir / "phase6_aggregation_integrity.json").write_text(json.dumps(result["integrity"], indent=2), encoding="utf-8")
        _write_report(result, p5_global_eval, p4_ref, class_names, reports_dir / "phase6_fedavg_report.md")
    else:
        (reports_dir / f"{prefix}_fedavg_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (reports_dir / f"{prefix}_resource_usage.json").write_text(json.dumps(result["resource_usage"], indent=2), encoding="utf-8")
        (reports_dir / f"{prefix}_aggregation_integrity.json").write_text(json.dumps(result["integrity"], indent=2), encoding="utf-8")
        _write_report(result, p5_global_eval, p4_ref, class_names, reports_dir / f"{prefix}_fedavg_report.md")

    print(
        f"[Phase 6 FedAvg] Complete ({args.source}, alpha={alpha}): "
        f"best_round=R{result['best_val_round']}, "
        f"val_macro_f1={result['best_global_val_metrics']['macro_f1']:.4f}, "
        f"test_macro_f1={result['global_test_metrics_best_val_ckpt']['macro_f1']:.4f}, "
        f"runtime={result['resource_usage']['total_experiment_runtime_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
