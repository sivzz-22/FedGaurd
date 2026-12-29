"""Phase 5 CLI entrypoint: sequential independent 5-client local training."""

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
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.partitioning import ClientPartitionView, dirichlet_partition_indices, load_partition_indices
from src.training.client_trainer import run_independent_clients_experiment
from src.training.local_trainer import resolve_device


def _load_or_create_views(
    source: str,
    alpha: float,
    cfg: dict[str, Any],
    num_classes: int,
) -> tuple[list[ClientPartitionView], list[ClientPartitionView], Path]:
    processed_dir = ROOT / cfg["paths"]["processed_data_dir"]
    part_root = ROOT / cfg["partitioning"]["output_dir"]
    num_clients = int(cfg["client_training"]["num_clients"])
    seed = int(cfg["client_training"]["seed"])
    val_offset = int(cfg["partitioning"]["val_seed_offset"])

    if source == "full":
        data_dir = processed_dir
        alpha_dir = part_root / f"alpha_{alpha}"
        if not (alpha_dir / "client_train_indices.npz").exists():
            raise FileNotFoundError(f"Missing Phase 3 partition: {alpha_dir}")
        tr_idx_list = load_partition_indices(alpha_dir / "client_train_indices.npz", num_clients)
        va_idx_list = load_partition_indices(alpha_dir / "client_val_indices.npz", num_clients)
    else:
        data_dir = processed_dir / "subsets" / source
        alpha_dir = part_root / f"subset_{source}" / f"alpha_{alpha}"
        if (alpha_dir / "client_train_indices.npz").exists():
            tr_idx_list = load_partition_indices(alpha_dir / "client_train_indices.npz", num_clients)
            va_idx_list = load_partition_indices(alpha_dir / "client_val_indices.npz", num_clients)
        else:
            alpha_dir.mkdir(parents=True, exist_ok=True)
            y_tr = np.load(data_dir / "y_train.npy")
            y_va = np.load(data_dir / "y_val.npy")
            tr_idx_list, _ = dirichlet_partition_indices(
                y_tr, num_clients, alpha, seed, num_classes, min_client_samples=50, max_retries=20
            )
            va_idx_list, _ = dirichlet_partition_indices(
                y_va, num_clients, alpha, seed + val_offset, num_classes, min_client_samples=20, max_retries=20
            )
            np.savez_compressed(alpha_dir / "client_train_indices.npz", **{f"client_{i}": tr_idx_list[i] for i in range(num_clients)})
            np.savez_compressed(alpha_dir / "client_val_indices.npz", **{f"client_{i}": va_idx_list[i] for i in range(num_clients)})

    train_views = [
        ClientPartitionView(data_dir / "X_train.npy", data_dir / "y_train.npy", tr_idx_list[i], client_id=i)
        for i in range(num_clients)
    ]
    val_views = [
        ClientPartitionView(data_dir / "X_val.npy", data_dir / "y_val.npy", va_idx_list[i], client_id=i)
        for i in range(num_clients)
    ]
    return train_views, val_views, data_dir


def _save_phase5_plots(
    result: dict[str, Any],
    class_names: list[str],
    dist_path: Path,
    curves_path: Path,
) -> None:
    colors = ["#2E86AB", "#E63946", "#F4A261", "#2A9D8F", "#6C5CE7", "#E84393", "#00B894"]
    clients = result["clients"]
    labels = [f"C{c['client_id']}" for c in clients]
    x = np.arange(len(clients))

    # 1) Class distribution across clients (counts + 100% composition)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    b_cnt = np.zeros(len(clients))
    b_pct = np.zeros(len(clients))
    for k, cname in enumerate(class_names):
        cnts = np.array([c["train_class_counts"][cname] for c in clients], dtype=np.float64)
        totals = np.maximum(1.0, np.array([c["num_train_samples"] for c in clients], dtype=np.float64))
        pcts = cnts / totals * 100.0
        axes[0].bar(x, cnts, bottom=b_cnt, label=cname, color=colors[k % len(colors)])
        axes[1].bar(x, pcts, bottom=b_pct, label=cname, color=colors[k % len(colors)])
        b_cnt += cnts
        b_pct += pcts

    axes[0].set_title(f"Client Training Counts (α={result['alpha']}, {result['dataset_source']})")
    axes[0].set_ylabel("Samples")
    axes[0].set_xticks(x, labels)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_title(f"Client Class Composition % (α={result['alpha']})")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_ylim(0, 102)
    axes[1].set_xticks(x, labels)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(class_names), bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Client comparison bars / curves (train vs val loss & accuracy & F1_present & delta L2)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    tr_losses = [c["epoch_history"][-1]["train_loss"] for c in clients]
    va_losses = [c["final_val_loss"] for c in clients]
    va_accs = [c["final_val_accuracy"] for c in clients]
    va_f1s = [c["final_val_macro_f1_present"] for c in clients]
    deltas = [c["parameter_deltas"]["total_l2_delta"] for c in clients]

    w = 0.36
    axes[0].bar(x - w / 2, tr_losses, width=w, label="Train Loss", color="#2E86AB")
    axes[0].bar(x + w / 2, va_losses, width=w, label="Val Loss", color="#E63946")
    axes[0].set_title("Final Local Loss per Client")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x - w / 2, va_accs, width=w, label="Val Accuracy", color="#2A9D8F")
    axes[1].bar(x + w / 2, va_f1s, width=w, label="Val Macro-F1 (present)", color="#F4A261")
    axes[1].set_title("Local Validation Metrics")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1.24)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    bars = axes[2].bar(x, deltas, color="#6C5CE7", alpha=0.9)
    for b, dv in zip(bars, deltas):
        axes[2].text(b.get_x() + b.get_width() / 2, dv, f"{dv:.2f}", ha="center", va="bottom", fontsize=8)
    axes[2].set_title("Weight Update L2 Norm vs Init")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylabel("||θ_client - θ_init||_2")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(result: dict[str, Any], class_names: list[str], out_path: Path) -> None:
    lines = [
        f"# FedGuard — Phase 5 Independent Client Local Training Report (`{result['dataset_source']}`, α=`{result['alpha']}`)",
        "",
        "> **Scope**: Five clients trained **independently and sequentially** from the **exact same global initialization**. No aggregation (FedAvg / FedGuard) is performed in Phase 5.",
        "",
        "## 1. Run Summary",
        "",
        f"- **Dataset source**: `{result['dataset_source']}`",
        f"- **Dirichlet alpha**: `{result['alpha']}` | **Num clients**: `{result['num_clients']}`",
        f"- **Local epochs**: `{result['local_epochs']}` | **Batch size**: `{result['batch_size']}` | **Device**: `{result['device']}`",
        f"- **Common global init SHA-256**: `{result['global_init_hash']}`",
        f"- **All clients started from identical init hash**: `{result['all_init_hashes_identical']}`",
        f"- **All clients changed weights**: `{result['all_weights_changed']}` (unique final hashes: `{result['unique_final_hashes']}` / `{result['num_clients']}`)",
        f"- **All client models compatible**: `{result['compatibility']['all_compatible']}`",
        f"- **Total runtime**: `{result['total_runtime_seconds']:.2f} s`",
        f"- **Peak process RSS**: `{result['resource_usage']['peak_process_rss_mb']:.2f} MiB`",
        f"- **Peak GPU VRAM allocated / reserved**: `{result['resource_usage']['peak_gpu_allocated_mb']:.2f} MiB` / `{result['resource_usage']['peak_gpu_reserved_mb']:.2f} MiB`",
        "",
        "## 2. Per-Client Summary",
        "",
        "| Client | Train Rows | Val Rows | Train Loss | Val Loss | Val Acc | Val Macro-F1 (present) | Val Macro-F1 (all 7) | L2 Delta vs Init | Runtime (s) | Missing Train | Zero-Support Val |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in result["clients"]:
        tl = c["epoch_history"][-1]["train_loss"]
        mt = ", ".join(c["missing_train_classes"]) if c["missing_train_classes"] else "None"
        mv = ", ".join(c["zero_support_val_classes"]) if c["zero_support_val_classes"] else "None"
        lines.append(
            f"| `client_{c['client_id']}` | {c['num_train_samples']:,} | {c['num_val_samples']:,} | "
            f"{tl:.4f} | {c['final_val_loss']:.4f} | {c['final_val_accuracy']:.4f} | "
            f"{c['final_val_macro_f1_present']:.4f} | {c['final_val_macro_f1_all7']:.4f} | "
            f"{c['parameter_deltas']['total_l2_delta']:.4f} | {c['runtime_seconds']:.1f} | {mt} | {mv} |"
        )

    lines.extend(["", "## 3. Per-Client Model Weight Hashes", "", "| Client | Init Hash (prefix) | Final Hash (prefix) | FE L2 Δ | Head L2 Δ | Checkpoint |", "|---|---|---|---:|---:|---|"])
    for c in result["clients"]:
        ckpt_rel = str(c["checkpoint_path"]).replace("\\", "/") if "checkpoint_path" in c else "-"
        lines.append(
            f"| `client_{c['client_id']}` | `{c['initial_weight_hash'][:16]}` | `{c['final_weight_hash'][:16]}` | "
            f"{c['parameter_deltas']['feature_extractor_l2_delta']:.4f} | "
            f"{c['parameter_deltas']['classifier_head_l2_delta']:.4f} | `{ckpt_rel}` |"
        )

    lines.extend(["", "## 4. Per-Class Validation F1 per Client (Support in Parentheses)", "", "| Class | " + " | ".join(f"client_{c['client_id']}" for c in result["clients"]) + " |", "|---|" + "---:|" * len(result["clients"])])
    for cname in class_names:
        cells = []
        for c in result["clients"]:
            m = c["per_class_val_metrics"][cname]
            cells.append("N/A (0)" if int(m["support"]) == 0 else f"{m['f1']:.3f} ({m['support']:,})")
        lines.append(f"| `{cname}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 5. Parameter Delta per Classifier Head Class Row (L2 Norm)", "", "| Class | " + " | ".join(f"client_{c['client_id']}" for c in result["clients"]) + " |", "|---|" + "---:|" * len(result["clients"])])
    for k, cname in enumerate(class_names):
        cells = [f"{c['parameter_deltas']['per_class_classifier_row_l2_delta'][str(k)]:.4f}" for c in result["clients"]]
        lines.append(f"| `{cname}` | " + " | ".join(cells) + " |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rel_paths_in_result(result: dict[str, Any]) -> dict[str, Any]:
    out = dict(result)
    out["init_checkpoint_path"] = Path(result["init_checkpoint_path"]).relative_to(ROOT).as_posix()
    clients = []
    for c in result["clients"]:
        cc = dict(c)
        if "checkpoint_path" in cc:
            cc["checkpoint_path"] = Path(cc["checkpoint_path"]).relative_to(ROOT).as_posix()
        clients.append(cc)
    out["clients"] = clients
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5 sequential independent client training.")
    parser.add_argument("--source", default="dev_100k", choices=["dev_100k", "dev_300k", "full"])
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--report-prefix", default=None, help="Optional prefix for reports (e.g. phase5_dev100k)")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    ccfg = cfg["client_training"]
    mcfg = cfg["model"]
    artifacts_dir = ROOT / cfg["paths"]["artifacts_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(args.alpha if args.alpha is not None else ccfg["default_alpha"])
    local_epochs = int(args.local_epochs if args.local_epochs is not None else ccfg["local_epochs"])
    feature_list: list[str] = json.loads((artifacts_dir / "feature_list.json").read_text(encoding="utf-8"))
    label_map = json.loads((artifacts_dir / "label_mapping.json").read_text(encoding="utf-8"))
    class_names: list[str] = list(label_map["final_classes"])
    device = resolve_device(str(ccfg["device"]))

    train_views, val_views, _ = _load_or_create_views(args.source, alpha, cfg, len(class_names))
    if args.source == "full":
        save_dir = ROOT / str(ccfg["save_root"]) / f"alpha_{alpha}"
    else:
        save_dir = ROOT / str(ccfg["save_root"]) / f"{args.source}_alpha_{alpha}"

    print(f"[Phase 5] Running independent 5-client training: source={args.source}, alpha={alpha}, epochs={local_epochs}, device={device}")
    result = run_independent_clients_experiment(
        model_cfg=mcfg,
        train_views=train_views,
        val_views=val_views,
        class_names=class_names,
        feature_columns=feature_list,
        alpha=alpha,
        device=device,
        save_dir=save_dir,
        local_epochs=local_epochs,
        batch_size=int(ccfg["batch_size"]),
        eval_batch_size=int(ccfg["eval_batch_size"]),
        optimizer_name=str(ccfg["optimizer"]),
        learning_rate=float(ccfg["learning_rate"]),
        weight_decay=float(ccfg["weight_decay"]),
        seed=int(ccfg["seed"]),
        verbose=True,
    )
    result["dataset_source"] = args.source
    result = _rel_paths_in_result(result)

    prefix = args.report_prefix or ("phase5" if args.source == "full" else f"phase5_{args.source}")
    dist_png = reports_dir / f"{prefix}_client_class_distribution.png"
    curves_png = reports_dir / f"{prefix}_client_training_curves.png"
    _save_phase5_plots(result, class_names, dist_png, curves_png)

    if prefix == "phase5":
        (reports_dir / "phase5_client_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (reports_dir / "phase5_model_compatibility.json").write_text(json.dumps(result["compatibility"], indent=2), encoding="utf-8")
        (reports_dir / "phase5_resource_usage.json").write_text(json.dumps(result["resource_usage"], indent=2), encoding="utf-8")
        _write_markdown_report(result, class_names, reports_dir / "phase5_client_training_report.md")
    else:
        (reports_dir / f"{prefix}_client_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (reports_dir / f"{prefix}_model_compatibility.json").write_text(json.dumps(result["compatibility"], indent=2), encoding="utf-8")
        (reports_dir / f"{prefix}_resource_usage.json").write_text(json.dumps(result["resource_usage"], indent=2), encoding="utf-8")
        _write_markdown_report(result, class_names, reports_dir / f"{prefix}_client_training_report.md")

    print(
        f"[Phase 5] Done ({args.source}, alpha={alpha}): "
        f"init_identical={result['all_init_hashes_identical']}, "
        f"all_compatible={result['compatibility']['all_compatible']}, "
        f"runtime={result['total_runtime_seconds']}s, "
        f"peak_rss={result['resource_usage']['peak_process_rss_mb']} MiB, "
        f"peak_gpu={result['resource_usage']['peak_gpu_allocated_mb']} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
