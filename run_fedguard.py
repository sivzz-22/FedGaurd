"""Phase 7 CLI entrypoint: FedGuard class-aware aggregation runner & comparison reports."""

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

from run_client_training import _load_or_create_views
from src.federated.fedguard import run_fedguard_experiment
from src.training.local_trainer import resolve_device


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


def _predicted_class_counts(cm: list[list[int]], class_names: list[str]) -> dict[str, int]:
    arr = np.asarray(cm, dtype=np.int64)
    col_sums = arr.sum(axis=0)
    return {class_names[k]: int(col_sums[k]) for k in range(len(class_names))}


def _save_phase7_plots(
    fg_result: dict[str, Any],
    fa_result: dict[str, Any] | None,
    p4_ref: dict[str, Any] | None,
    class_names: list[str],
    model_cmp_png: Path,
    per_class_png: Path,
    cm_png: Path,
) -> None:
    rounds = [r["round"] for r in fg_result["rounds"]]
    fg_loss = [r["global_val_metrics"]["loss"] for r in fg_result["rounds"]]
    fg_acc = [r["global_val_metrics"]["accuracy"] for r in fg_result["rounds"]]
    fg_mf1 = [r["global_val_metrics"]["macro_f1"] for r in fg_result["rounds"]]

    # 1) Model comparison across rounds (FedGuard vs FedAvg vs optional Centralized ref)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    axes[0].plot(rounds, fg_loss, marker="o", linewidth=2, color="#2A9D8F", label="FedGuard (Class-Aware)")
    if fa_result is not None:
        fa_loss = [r["global_val_metrics"]["loss"] for r in fa_result["rounds"]]
        axes[0].plot(rounds, fa_loss, marker="s", linewidth=2, linestyle="--", color="#E63946", label="FedAvg (Baseline)")
    axes[0].set_title(f"Global Validation Loss ({fg_result['dataset_source']}, α={fg_result['alpha']})")
    axes[0].set_xlabel("Communication Round")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(rounds)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(rounds, fg_mf1, marker="o", linewidth=2.2, color="#2A9D8F", label="FedGuard Macro-F1")
    axes[1].plot(rounds, fg_acc, marker="^", linewidth=1.6, color="#2E86AB", linestyle=":", label="FedGuard Accuracy")
    if fa_result is not None:
        fa_mf1 = [r["global_val_metrics"]["macro_f1"] for r in fa_result["rounds"]]
        axes[1].plot(rounds, fa_mf1, marker="s", linewidth=2.0, linestyle="--", color="#E63946", label="FedAvg Macro-F1")
    if p4_ref is not None:
        axes[1].axhline(p4_ref["macro_f1"], color="#6C5CE7", linestyle="-.", linewidth=1.5, label=f"Centralized Macro-F1 ({p4_ref['macro_f1']:.3f})")
    axes[1].set_title(f"Macro-F1 & Accuracy ({fg_result['dataset_source']}, α={fg_result['alpha']})")
    axes[1].set_xlabel("Communication Round")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(rounds)
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(model_cmp_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2) Per-class F1 & Recall comparison on global TEST (best val checkpoints)
    fg_test = fg_result["global_test_metrics_best_val_ckpt"] or fg_result["best_global_val_metrics"]
    fa_test = (
        (fa_result["global_test_metrics_best_val_ckpt"] or fa_result["best_global_val_metrics"])
        if fa_result is not None
        else None
    )
    x = np.arange(len(class_names))
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9), sharey=True)

    for ax, metric_key, title in (
        (axes[0], "f1", "Per-Class F1 (Global Test)"),
        (axes[1], "recall", "Per-Class Recall (Global Test)"),
    ):
        series: list[tuple[str, list[float], str]] = []
        if p4_ref is not None:
            series.append(("Centralized CNN (P4)", [p4_ref["per_class"][c][metric_key] for c in class_names], "#6C5CE7"))
        if fa_test is not None:
            series.append(("FedAvg (P6)", [fa_test["per_class"][c][metric_key] for c in class_names], "#E63946"))
        series.append(("FedGuard (P7)", [fg_test["per_class"][c][metric_key] for c in class_names], "#2A9D8F"))

        w = 0.78 / len(series)
        for i, (lbl, vals, col) in enumerate(series):
            off = (i - (len(series) - 1) / 2.0) * w
            ax.bar(x + off, vals, width=w, label=lbl, color=col)
        ax.set_xticks(x, class_names, rotation=28, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, loc="upper center", ncol=len(series))
    axes[0].set_ylabel("Score")
    fig.tight_layout()
    fig.savefig(per_class_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3) FedGuard Confusion Matrix (global test, best val checkpoint)
    cm = np.asarray(fg_test["confusion_matrix"], dtype=np.int64)
    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=100)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"FedGuard Global Test — Confusion Matrix ({fg_result['dataset_source']}, α={fg_result['alpha']})")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            pct = cm_norm[i, j]
            cnt = int(cm[i, j])
            ax.text(j, i, f"{pct:.1f}%\n({cnt:,})", ha="center", va="center", color="white" if pct > 55 else "black", fontsize=7.0)
    fig.colorbar(im, ax=ax, shrink=0.82, label="Row-Normalized Recall (%)")
    fig.tight_layout()
    fig.savefig(cm_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    fg_result: dict[str, Any],
    fa_result: dict[str, Any] | None,
    p4_ref: dict[str, Any] | None,
    class_names: list[str],
    out_path: Path,
) -> None:
    fg_val = fg_result["best_global_val_metrics"]
    fg_test = fg_result["global_test_metrics_best_val_ckpt"]
    ru = fg_result["resource_usage"]
    integ = fg_result["integrity"]

    fa_val = fa_result["best_global_val_metrics"] if fa_result else None
    fa_test = fa_result["global_test_metrics_best_val_ckpt"] if fa_result else None
    parity_hash_match = (
        fg_result["init_global_hash"] == fa_result["init_global_hash"] if fa_result else None
    )

    lines = [
        f"# FedGuard — Phase 7 Class-Aware Federated Aggregation Report (`{fg_result['dataset_source']}`, α=`{fg_result['alpha']}`)",
        "",
        "> **Fairness Parity**: Exact same CNN architecture, seed (`42`), initial global hash, optimizer (`AdamW`), learning rate (`0.001`), batch size (`32`), local epochs (`1`), communication rounds (`5`), and Phase 3 partitions as Phase 6 FedAvg. Test set evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.",
        "",
        "## 1. Run Summary & Integrity",
        "",
        f"- **Dataset source**: `{fg_result['dataset_source']}` | **Alpha**: `{fg_result['alpha']}` | **Clients**: `{fg_result['num_clients']}`",
        f"- **Rounds**: `{fg_result['num_rounds']}` | **Local epochs**: `{fg_result['local_epochs']}` | **Batch size**: `{fg_result['batch_size']}`",
        f"- **Initial global SHA-256**: `{fg_result['init_global_hash']}`",
        f"- **Exact init hash match with Phase 6 FedAvg**: `{parity_hash_match}`",
        f"- **Best validation round**: `R{fg_result['best_val_round']}`",
        f"- **All rounds client init == global hash**: `{integ['all_rounds_init_verified']}`",
        f"- **All rounds global weights changed**: `{integ['all_rounds_weights_changed']}`",
        f"- **All rounds client/global states unmutated**: `{integ['all_rounds_client_states_unmutated']}`",
        f"- **All shared & class-aware weights valid**: `{integ['all_shared_weights_sum_to_one'] and integ['all_class_weights_valid']}`",
        f"- **Best / Final checkpoints**: `{fg_result['best_checkpoint_path']}` / `{fg_result['final_checkpoint_path']}`",
        "",
        "## 2. Round-by-Round Global Validation Comparison",
        "",
        "| Round | FedGuard Loss | FedGuard Acc | FedGuard Macro-F1 | FedGuard W-F1 | FedAvg Macro-F1 | Δ Macro-F1 (FG − FA) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, rl in enumerate(fg_result["rounds"]):
        vm = rl["global_val_metrics"]
        if fa_result and i < len(fa_result["rounds"]):
            fa_mf1 = fa_result["rounds"][i]["global_val_metrics"]["macro_f1"]
            delta_s = f"{vm['macro_f1'] - fa_mf1:+.4f}"
            fa_s = f"{fa_mf1:.4f}"
        else:
            fa_s, delta_s = "N/A", "N/A"
        lines.append(
            f"| R{rl['round']} | {vm['loss']:.4f} | {vm['accuracy']:.4f} | {vm['macro_f1']:.4f} | "
            f"{vm['weighted_f1']:.4f} | {fa_s} | {delta_s} |"
        )

    lines.extend(
        [
            "",
            "## 3. Global Test Comparison (Best Validation Checkpoints)",
            "",
            "| Method | Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if p4_ref is not None:
        lines.append(
            f"| Centralized CNN (Phase 4) | `{fg_result['dataset_source']}` test | {p4_ref['loss']:.4f} | "
            f"{p4_ref['accuracy']:.4f} | {p4_ref['precision_macro']:.4f} | {p4_ref['recall_macro']:.4f} | "
            f"{p4_ref['macro_f1']:.4f} | {p4_ref['weighted_f1']:.4f} |"
        )
    if fa_test is not None:
        lines.append(
            f"| FedAvg (Phase 6, R{fa_result['best_val_round']}) | `{fg_result['dataset_source']}` test | {fa_test['loss']:.4f} | "
            f"{fa_test['accuracy']:.4f} | {fa_test['precision_macro']:.4f} | {fa_test['recall_macro']:.4f} | "
            f"{fa_test['macro_f1']:.4f} | {fa_test['weighted_f1']:.4f} |"
        )
    if fg_test is not None:
        lines.append(
            f"| **FedGuard (Phase 7, R{fg_result['best_val_round']})** | `{fg_result['dataset_source']}` test | {fg_test['loss']:.4f} | "
            f"{fg_test['accuracy']:.4f} | {fg_test['precision_macro']:.4f} | {fg_test['recall_macro']:.4f} | "
            f"{fg_test['macro_f1']:.4f} | {fg_test['weighted_f1']:.4f} |"
        )
    if fa_test is not None and fg_test is not None:
        lines.append("")
        lines.append(
            f"- **Measured Δ Macro-F1 (FedGuard − FedAvg, global test)**: **`{fg_test['macro_f1'] - fa_test['macro_f1']:+.4f}`**"
        )
        lines.append(
            f"- **Measured Δ Accuracy (FedGuard − FedAvg, global test)**: **`{fg_test['accuracy'] - fa_test['accuracy']:+.4f}`**"
        )
        lines.append(
            f"- **Measured Δ Weighted-F1 (FedGuard − FedAvg, global test)**: **`{fg_test['weighted_f1'] - fa_test['weighted_f1']:+.4f}`**"
        )
    if p4_ref is None:
        lines.append("")
        lines.append("> **Note**: Phase 4 Centralized CNN was trained on `dev_100k` (not `full`), so it is intentionally omitted from the `full` global test table above to prevent comparing mismatched datasets. Fair full-dataset centralized CNN vs FedAvg vs FedGuard comparison will run in Phase 8.")

    # Per-class comparison table
    lines.extend(
        [
            "",
            "## 4. Per-Class Global Test Metrics (FedGuard vs FedAvg)",
            "",
            "| Class | Support | FG Prec | FG Rec | FG F1 | FA Rec | FA F1 | Δ Recall (FG−FA) | Δ F1 (FG−FA) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    ref_fg = fg_test or fg_val
    ref_fa = fa_test or fa_val
    for cname in class_names:
        m = ref_fg["per_class"][cname]
        if ref_fa:
            fm = ref_fa["per_class"][cname]
            lines.append(
                f"| `{cname}` | {m['support']:,} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
                f"{fm['recall']:.4f} | {fm['f1']:.4f} | {m['recall'] - fm['recall']:+.4f} | {m['f1'] - fm['f1']:+.4f} |"
            )
        else:
            lines.append(
                f"| `{cname}` | {m['support']:,} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | N/A | N/A | N/A | N/A |"
            )

    # Predicted class distribution
    pred_fg = _predicted_class_counts(ref_fg["confusion_matrix"], class_names)
    pred_fa = _predicted_class_counts(ref_fa["confusion_matrix"], class_names) if ref_fa else None
    lines.extend(["", "## 5. Predicted Class Distribution (Global Test)", "", "| Class | True Support | FedGuard Predicted | FedAvg Predicted |", "|---|---:|---:|---:|"])
    for cname in class_names:
        sup = ref_fg["per_class"][cname]["support"]
        fa_p = f"{pred_fa[cname]:,}" if pred_fa else "N/A"
        lines.append(f"| `{cname}` | {sup:,} | {pred_fg[cname]:,} | {fa_p} |")

    # Confusion matrix
    lines.extend(["", "## 6. FedGuard Confusion Matrix (Global Test)", "", "| True \\ Pred | " + " | ".join(class_names) + " |", "|---|" + "---:|" * len(class_names)])
    for i, cname in enumerate(class_names):
        lines.append(f"| **`{cname}`** | " + " | ".join(f"{v:,}" for v in ref_fg["confusion_matrix"][i]) + " |")

    # Aggregation weights example (Round 1 — identical counts across rounds)
    r1_agg = fg_result["rounds"][0]["aggregation"]
    lines.extend(
        [
            "",
            "## 7. Class-Aware Aggregation Weights vs Standard FedAvg",
            "",
            f"- **Shared feature-extractor FedAvg weights `p_k`** (from counts `{r1_agg['sample_counts']}`): `{[round(w, 4) for w in r1_agg['shared_extractor_weights']]}`",
            f"- **Zero-support classes (R1)**: `{r1_agg['zero_support_class_names'] or 'None'}`",
            "",
            "| Class | Client Train Counts | Contrib. | FedGuard `w_kc` (C0..C4) | FedAvg `p_k` (C0..C4) |",
            "|---|---|---:|---|---|",
        ]
    )
    for cname in class_names:
        pc = r1_agg["per_class"][cname]
        fg_ws = ", ".join(f"{w:.3f}" for w in pc["class_aware_weights"])
        fa_ws = ", ".join(f"{w:.3f}" for w in pc["fedavg_sample_weights_for_comparison"])
        lines.append(
            f"| **`{cname}`** | `{pc['client_class_counts']}` | {pc['num_contributing_clients']} | `[{fg_ws}]` | `[{fa_ws}]` |"
        )

    lines.extend(
        [
            "",
            "## 8. Resource Usage",
            "",
            f"- **Total runtime**: `{ru['total_experiment_runtime_seconds']:.2f} s` (local train: `{ru['total_local_training_seconds']:.2f} s`, aggregation: `{ru['total_aggregation_seconds']:.4f} s`)",
            f"- **Peak process RSS**: `{ru['peak_process_rss_mb']:.2f} MiB`",
            f"- **Peak GPU VRAM allocated / reserved**: `{ru['peak_gpu_allocated_mb']:.2f} MiB` / `{ru['peak_gpu_reserved_mb']:.2f} MiB`",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 FedGuard class-aware aggregation.")
    parser.add_argument("--source", default="dev_100k", choices=["dev_100k", "dev_300k", "full"])
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--report-prefix", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    fgcfg = cfg["fedguard"]
    mcfg = cfg["model"]
    artifacts_dir = ROOT / cfg["paths"]["artifacts_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(args.alpha if args.alpha is not None else fgcfg["default_alpha"])
    num_rounds = int(args.rounds if args.rounds is not None else fgcfg["num_rounds"])
    local_epochs = int(args.local_epochs if args.local_epochs is not None else fgcfg["local_epochs"])

    feature_list: list[str] = json.loads((artifacts_dir / "feature_list.json").read_text(encoding="utf-8"))
    label_map = json.loads((artifacts_dir / "label_mapping.json").read_text(encoding="utf-8"))
    class_names: list[str] = list(label_map["final_classes"])
    device = resolve_device(str(fgcfg["device"]))

    train_views, val_views, data_dir = _load_or_create_views(args.source, alpha, cfg, len(class_names))
    X_global_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
    y_global_val = np.load(data_dir / "y_val.npy", mmap_mode="r")
    X_global_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_global_test = np.load(data_dir / "y_test.npy", mmap_mode="r")

    save_dir = ROOT / str(fgcfg["save_root"]) / (f"alpha_{alpha}" if args.source == "full" else f"{args.source}_alpha_{alpha}")
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print(
        f"[Phase 7 FedGuard] source={args.source}, alpha={alpha}, rounds={num_rounds}, "
        f"local_epochs={local_epochs}, device={device}"
    )
    fg_result = run_fedguard_experiment(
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
        batch_size=int(fgcfg["batch_size"]),
        eval_batch_size=int(fgcfg["eval_batch_size"]),
        optimizer_name=str(fgcfg["optimizer"]),
        learning_rate=float(fgcfg["learning_rate"]),
        weight_decay=float(fgcfg["weight_decay"]),
        seed=int(fgcfg["seed"]),
        int_buffer_policy=str(fgcfg.get("int_buffer_policy", "max")),
        verbose=True,
    )
    fg_result["dataset_source"] = args.source
    fg_result = _rel_paths(fg_result)

    # Load matching Phase 6 FedAvg & optional Phase 4 Centralized CNN baseline for apples-to-apples comparison
    fa_prefix = "phase6" if args.source == "full" else f"phase6_{args.source.replace('_', '')}"
    fa_path = reports_dir / f"{fa_prefix}_fedavg_metrics.json"
    fa_result = json.loads(fa_path.read_text(encoding="utf-8")) if fa_path.exists() else None
    p4_ref = None
    if args.source == "dev_100k" and (reports_dir / "phase4_metrics.json").exists():
        p4_ref = json.loads((reports_dir / "phase4_metrics.json").read_text(encoding="utf-8"))["dev_test_metrics_best_ckpt"]

    prefix = args.report_prefix or ("phase7" if args.source == "full" else f"phase7_{args.source}")
    _save_phase7_plots(
        fg_result,
        fa_result,
        p4_ref,
        class_names,
        model_cmp_png=reports_dir / f"{prefix}_model_comparison.png",
        per_class_png=reports_dir / f"{prefix}_per_class_comparison.png",
        cm_png=reports_dir / f"{prefix}_confusion_matrix.png",
    )

    weights_payload = {
        "dataset_source": args.source,
        "alpha": alpha,
        "rounds": [
            {
                "round": rl["round"],
                "shared_extractor_weights": rl["aggregation"]["shared_extractor_weights"],
                "zero_support_class_names": rl["aggregation"]["zero_support_class_names"],
                "per_class": rl["aggregation"]["per_class"],
            }
            for rl in fg_result["rounds"]
        ],
    }

    (reports_dir / f"{prefix}_fedguard_metrics.json").write_text(json.dumps(fg_result, indent=2), encoding="utf-8")
    (reports_dir / f"{prefix}_aggregation_weights.json").write_text(json.dumps(weights_payload, indent=2), encoding="utf-8")
    (reports_dir / f"{prefix}_aggregation_integrity.json").write_text(json.dumps(fg_result["integrity"], indent=2), encoding="utf-8")
    (reports_dir / f"{prefix}_resource_usage.json").write_text(json.dumps(fg_result["resource_usage"], indent=2), encoding="utf-8")
    _write_report(fg_result, fa_result, p4_ref, class_names, reports_dir / f"{prefix}_fedguard_report.md")

    print(
        f"[Phase 7 FedGuard] Complete ({args.source}, alpha={alpha}): "
        f"best_round=R{fg_result['best_val_round']}, "
        f"val_macro_f1={fg_result['best_global_val_metrics']['macro_f1']:.4f}, "
        f"test_macro_f1={fg_result['global_test_metrics_best_val_ckpt']['macro_f1']:.4f}, "
        f"runtime={fg_result['resource_usage']['total_experiment_runtime_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
