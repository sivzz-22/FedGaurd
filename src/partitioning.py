"""FedGuard Phase 3: Reproducible Dirichlet Non-IID client partitioning (memory-efficient)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import yaml


def _get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _largest_remainder_counts(proportions: np.ndarray, total: int) -> np.ndarray:
    """Convert non-negative probability vector into integer counts summing exactly to total."""
    if total == 0:
        return np.zeros(len(proportions), dtype=np.int64)
    props = np.asarray(proportions, dtype=np.float64)
    props = np.maximum(props, 0.0)
    s = props.sum()
    if s <= 0.0:
        props = np.full(len(props), 1.0 / len(props), dtype=np.float64)
    else:
        props = props / s

    raw = props * total
    counts = np.floor(raw).astype(np.int64)
    remainder = total - int(counts.sum())
    if remainder > 0:
        frac = raw - counts
        top_idx = np.argsort(-frac, kind="mergesort")[:remainder]
        counts[top_idx] += 1
    elif remainder < 0:
        # Guard against rare floating-point edge cases
        frac = raw - counts
        bot_idx = np.argsort(frac, kind="mergesort")[:-remainder]
        counts[bot_idx] -= 1
    return counts


def dirichlet_partition_indices(
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    num_classes: int,
    min_client_samples: int = 1,
    max_retries: int = 20,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Partition dataset indices across clients using per-class Dirichlet sampling.

    Guarantees:
      - Every original index in [0, len(y)-1] is assigned to EXACTLY one client.
      - No duplication or loss of records.
      - Never forces every client to hold every class (missing classes preserved naturally).
      - If a client receives fewer than min_client_samples, retries deterministically
        with seed + attempt (up to max_retries); raises RuntimeError if still unusable.
    """
    if num_clients < 2:
        raise ValueError(f"num_clients must be >= 2, got {num_clients}")
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    y_arr = np.asarray(y, dtype=np.int64)
    n_total = len(y_arr)
    if n_total == 0:
        raise ValueError("Cannot partition empty label array.")

    last_sizes: list[int] = []
    for attempt in range(max_retries + 1):
        effective_seed = seed + attempt
        rng = np.random.default_rng(effective_seed)
        client_buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        sampled_props: dict[int, list[float]] = {}

        for cls_id in range(num_classes):
            cls_indices = np.flatnonzero(y_arr == cls_id)
            if len(cls_indices) == 0:
                sampled_props[cls_id] = [0.0] * num_clients
                continue
            rng.shuffle(cls_indices)
            props = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            sampled_props[cls_id] = [round(float(p), 6) for p in props]
            counts = _largest_remainder_counts(props, len(cls_indices))

            offset = 0
            for client_id, cnt in enumerate(counts):
                if cnt > 0:
                    client_buckets[client_id].append(cls_indices[offset : offset + cnt])
                    offset += int(cnt)

        client_indices = [
            np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
            for parts in client_buckets
        ]
        sizes = [len(idx) for idx in client_indices]
        last_sizes = sizes

        if min(sizes) >= min_client_samples:
            return client_indices, {
                "requested_seed": int(seed),
                "effective_seed": int(effective_seed),
                "retries_used": int(attempt),
                "min_client_samples_threshold": int(min_client_samples),
                "alpha": float(alpha),
                "num_clients": int(num_clients),
                "sampled_dirichlet_proportions": {str(k): v for k, v in sampled_props.items()},
            }

    raise RuntimeError(
        f"Failed to satisfy min_client_samples={min_client_samples} for alpha={alpha}, "
        f"num_clients={num_clients} after {max_retries + 1} deterministic attempts. "
        f"Last client sizes: {last_sizes}"
    )


def compute_partition_stats(
    y: np.ndarray,
    client_indices: list[np.ndarray],
    class_names: list[str],
) -> dict[str, Any]:
    """Compute exact class counts, percentages, missing classes, and heterogeneity metrics."""
    num_clients = len(client_indices)
    num_classes = len(class_names)
    global_counts = np.bincount(y.astype(np.int64), minlength=num_classes)
    global_probs = global_counts / max(1, int(global_counts.sum()))

    counts_matrix = np.zeros((num_clients, num_classes), dtype=np.int64)
    for cid, idxs in enumerate(client_indices):
        if len(idxs) > 0:
            counts_matrix[cid] = np.bincount(y[idxs].astype(np.int64), minlength=num_classes)

    per_client: list[dict[str, Any]] = []
    js_divergences: list[float] = []
    l1_distances: list[float] = []
    eps = 1e-12

    for cid in range(num_clients):
        row = counts_matrix[cid]
        total = int(row.sum())
        probs = (row / total) if total > 0 else np.zeros(num_classes, dtype=np.float64)
        missing = [class_names[k] for k in range(num_classes) if row[k] == 0]
        present = [class_names[k] for k in range(num_classes) if row[k] > 0]

        # Jensen-Shannon divergence (base 2, in [0, 1]) between client distribution and global distribution
        m = 0.5 * (probs + global_probs)
        kl_p = np.sum(np.where(probs > 0, probs * np.log2((probs + eps) / (m + eps)), 0.0))
        kl_q = np.sum(np.where(global_probs > 0, global_probs * np.log2((global_probs + eps) / (m + eps)), 0.0))
        js = float(0.5 * (kl_p + kl_q))
        l1 = float(0.5 * np.sum(np.abs(probs - global_probs)))  # Total variation distance in [0, 1]
        js_divergences.append(js)
        l1_distances.append(l1)

        per_client.append(
            {
                "client_id": cid,
                "client_name": f"client_{cid}",
                "total_samples": total,
                "class_counts": {class_names[k]: int(row[k]) for k in range(num_classes)},
                "class_percentages": {
                    class_names[k]: round(100.0 * float(probs[k]), 4) for k in range(num_classes)
                },
                "present_classes": present,
                "missing_classes": missing,
                "num_missing_classes": len(missing),
                "js_divergence_vs_global": round(js, 6),
                "tv_distance_vs_global": round(l1, 6),
            }
        )

    # Share of each class held by each client (sums to 100% down each column)
    class_share_by_client: dict[str, dict[str, float]] = {}
    for k, cls_name in enumerate(class_names):
        g = int(global_counts[k])
        class_share_by_client[cls_name] = {
            f"client_{cid}": round(100.0 * int(counts_matrix[cid, k]) / g, 4) if g > 0 else 0.0
            for cid in range(num_clients)
        }

    # Verify global class representation across union of clients
    union_counts = counts_matrix.sum(axis=0)
    represented_classes = [class_names[k] for k in range(num_classes) if union_counts[k] > 0]
    size_cv = float(np.std(counts_matrix.sum(axis=1)) / max(1e-9, np.mean(counts_matrix.sum(axis=1))))

    return {
        "total_samples": int(counts_matrix.sum()),
        "num_clients": num_clients,
        "client_sizes": [int(x) for x in counts_matrix.sum(axis=1)],
        "client_size_cv": round(size_cv, 6),
        "global_class_counts": {class_names[k]: int(global_counts[k]) for k in range(num_classes)},
        "represented_global_classes": represented_classes,
        "all_classes_represented": len(represented_classes) == num_classes,
        "total_missing_class_slots": int((counts_matrix == 0).sum()),
        "mean_js_divergence": round(float(np.mean(js_divergences)), 6),
        "mean_tv_distance": round(float(np.mean(l1_distances)), 6),
        "class_share_by_client_pct": class_share_by_client,
        "per_client": per_client,
    }


def _digest_partition(client_indices: list[np.ndarray]) -> str:
    h = hashlib.sha256()
    for cid, idx in enumerate(client_indices):
        h.update(f"c{cid}:{len(idx)}:".encode("ascii"))
        h.update(idx.astype(np.int64).tobytes())
    return h.hexdigest()


class ClientPartitionView:
    """Memory-efficient index-backed view of one client's local dataset.

    Reads only this client's slices from the memory-mapped array; never copies
    the full dataset into RAM.
    """

    def __init__(self, x_path: Path, y_path: Path, indices: np.ndarray, client_id: int) -> None:
        self.client_id = client_id
        self.x_path = Path(x_path)
        self.y_path = Path(y_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self._X_mmap = np.load(self.x_path, mmap_mode="r")
        self._y_all = np.load(self.y_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def get_batch(self, local_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        global_idx = self.indices[local_positions]
        return (
            np.asarray(self._X_mmap[global_idx], dtype=np.float32),
            np.asarray(self._y_all[global_idx], dtype=np.int64),
        )

    def get_labels(self) -> np.ndarray:
        return np.asarray(self._y_all[self.indices], dtype=np.int8)

    def class_counts(self, num_classes: int) -> np.ndarray:
        return np.bincount(self.get_labels().astype(np.int64), minlength=num_classes)


def load_partition_indices(npz_path: Path, num_clients: int) -> list[np.ndarray]:
    with np.load(npz_path) as data:
        return [np.asarray(data[f"client_{cid}"], dtype=np.int64) for cid in range(num_clients)]


def _save_visualizations(
    all_alpha_stats: dict[str, dict[str, Any]],
    class_names: list[str],
    default_alpha: float,
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    colors = ["#2E86AB", "#E63946", "#F4A261", "#2A9D8F", "#6C5CE7", "#E84393", "#00B894"]
    alpha_keys = sorted(all_alpha_stats.keys(), key=lambda a: float(a), reverse=True)

    # 1) Detailed stacked bar chart (counts + percentages) for default alpha
    def_key = str(default_alpha)
    if def_key in all_alpha_stats:
        tr = all_alpha_stats[def_key]["train"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        clients = [f"Client {c['client_id']}" for c in tr["per_client"]]
        x = np.arange(len(clients))

        bottom_cnt = np.zeros(len(clients))
        bottom_pct = np.zeros(len(clients))
        for k, cls_name in enumerate(class_names):
            cnts = np.array([c["class_counts"][cls_name] for c in tr["per_client"]], dtype=np.float64)
            pcts = np.array([c["class_percentages"][cls_name] for c in tr["per_client"]], dtype=np.float64)
            axes[0].bar(x, cnts, bottom=bottom_cnt, label=cls_name, color=colors[k % len(colors)])
            axes[1].bar(x, pcts, bottom=bottom_pct, label=cls_name, color=colors[k % len(colors)])
            bottom_cnt += cnts
            bottom_pct += pcts

        axes[0].set_title(f"Client Class Counts (α = {def_key}, Train Split)")
        axes[0].set_ylabel("Number of Samples")
        axes[0].set_xticks(x, clients)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        axes[1].set_title(f"Client Class Composition % (α = {def_key}, Train Split)")
        axes[1].set_ylabel("Share of Client Data (%)")
        axes[1].set_ylim(0, 102)
        axes[1].set_xticks(x, clients)
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)

        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(class_names), bbox_to_anchor=(0.5, 1.03), frameon=False)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p1 = figures_dir / f"client_class_distribution_alpha_{def_key}.png"
        fig.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p1))

    # 2) Side-by-side 100% stacked composition comparison across all alphas
    fig, axes = plt.subplots(1, len(alpha_keys), figsize=(5.2 * len(alpha_keys), 4.8), sharey=True)
    if len(alpha_keys) == 1:
        axes = [axes]
    for ax, a_key in zip(axes, alpha_keys):
        tr = all_alpha_stats[a_key]["train"]
        clients = [f"C{c['client_id']}" for c in tr["per_client"]]
        x = np.arange(len(clients))
        bottom = np.zeros(len(clients))
        for k, cls_name in enumerate(class_names):
            pcts = np.array([c["class_percentages"][cls_name] for c in tr["per_client"]], dtype=np.float64)
            ax.bar(x, pcts, bottom=bottom, label=cls_name, color=colors[k % len(colors)])
            bottom += pcts
        ax.set_title(f"α = {a_key} (mean JS = {tr['mean_js_divergence']:.3f})")
        ax.set_xticks(x, clients)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Share of Client Training Data (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(class_names), bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = figures_dir / "client_class_percentage_alpha_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3) Client total sample sizes across alphas
    fig, axes = plt.subplots(1, len(alpha_keys), figsize=(5.2 * len(alpha_keys), 4.2), sharey=False)
    if len(alpha_keys) == 1:
        axes = [axes]
    for ax, a_key in zip(axes, alpha_keys):
        tr = all_alpha_stats[a_key]["train"]
        clients = [f"C{c['client_id']}" for c in tr["per_client"]]
        sizes = tr["client_sizes"]
        bars = ax.bar(clients, sizes, color="#2E86AB", edgecolor="#1B4965", alpha=0.9)
        for bar, sz in zip(bars, sizes):
            ax.text(bar.get_x() + bar.get_width() / 2, sz, f"{sz:,}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"Client Sizes (α = {a_key}, CV = {tr['client_size_cv']:.2f})")
        ax.set_ylabel("Training Samples")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = figures_dir / "client_total_samples_alpha_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4) Heatmap of client share of each class (columns sum to 100%) across alphas
    fig, axes = plt.subplots(1, len(alpha_keys), figsize=(5.5 * len(alpha_keys), 4.6), sharey=True)
    if len(alpha_keys) == 1:
        axes = [axes]
    for ax, a_key in zip(axes, alpha_keys):
        tr = all_alpha_stats[a_key]["train"]
        n_clients = tr["num_clients"]
        mat = np.zeros((n_clients, len(class_names)), dtype=np.float64)
        for k, cls_name in enumerate(class_names):
            for cid in range(n_clients):
                mat[cid, k] = tr["class_share_by_client_pct"][cls_name][f"client_{cid}"]
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(n_clients), [f"Client {cid}" for cid in range(n_clients)], fontsize=9)
        ax.set_title(f"Class Share % (α = {a_key})")
        for cid in range(n_clients):
            for k in range(len(class_names)):
                val = mat[cid, k]
                txt_col = "white" if val > 55 else "black"
                ax.text(k, cid, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=7)
    fig.subplots_adjust(left=0.06, right=0.89, top=0.88, bottom=0.22, wspace=0.14)
    cax = fig.add_axes([0.91, 0.22, 0.016, 0.66])
    fig.colorbar(im, cax=cax, label="% of Global Class Samples on Client")
    p4 = figures_dir / "client_class_share_heatmap_alpha_comparison.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    return saved


def run_partitioning_pipeline(config_path: Path, dataset_source: str | None = None) -> dict[str, Any]:
    """Generate Dirichlet client partitions for all configured alphas and save reports."""
    t_start = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent

    processed_dir = root / cfg["paths"]["processed_data_dir"]
    artifacts_dir = root / cfg["paths"]["artifacts_dir"]
    reports_dir = root / cfg["paths"]["reports_dir"]
    pcfg = cfg["partitioning"]

    source = dataset_source or str(pcfg.get("dataset_source", "full"))
    if source == "full":
        data_dir = processed_dir
        out_root = root / pcfg["output_dir"]
    else:
        data_dir = processed_dir / "subsets" / source
        out_root = root / pcfg["output_dir"] / f"subset_{source}"

    figures_dir = root / pcfg.get("figures_dir", "reports/figures")
    out_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    label_map = json.loads((artifacts_dir / "label_mapping.json").read_text(encoding="utf-8"))
    class_names: list[str] = list(label_map["final_classes"])
    num_classes = len(class_names)

    num_clients = int(pcfg["num_clients"])
    alphas = [float(a) for a in pcfg["alphas"]]
    default_alpha = float(pcfg["default_alpha"])
    base_seed = int(pcfg["seed"])
    min_train = int(pcfg.get("min_client_samples_train", 500))
    min_eval = int(pcfg.get("min_client_samples_eval", 50))
    max_retries = int(pcfg.get("max_retries", 20))
    val_offset = int(pcfg.get("val_seed_offset", 1000))
    test_offset = int(pcfg.get("test_seed_offset", 2000))

    # Load compact int8 labels only (NO feature arrays loaded into RAM!)
    mem_start = _get_rss_mb()
    y_train = np.load(data_dir / "y_train.npy")
    y_val = np.load(data_dir / "y_val.npy")
    y_test = np.load(data_dir / "y_test.npy")

    all_alpha_stats: dict[str, dict[str, Any]] = {}
    reproducibility_checks: dict[str, Any] = {}
    peak_rss = _get_rss_mb()

    for alpha in alphas:
        alpha_key = str(alpha)
        alpha_dir = out_root / f"alpha_{alpha_key}"
        alpha_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Phase 3] Partitioning source={source}, alpha={alpha_key}, num_clients={num_clients}...")

        tr_idx, tr_meta = dirichlet_partition_indices(
            y_train, num_clients, alpha, base_seed, num_classes, min_train, max_retries
        )
        # Reproducibility verification (second independent run must match SHA-256 exactly)
        tr_idx_repeat, _ = dirichlet_partition_indices(
            y_train, num_clients, alpha, base_seed, num_classes, min_train, max_retries
        )
        digest_1 = _digest_partition(tr_idx)
        digest_2 = _digest_partition(tr_idx_repeat)
        if digest_1 != digest_2:
            raise RuntimeError(f"Non-reproducible partition detected for alpha={alpha_key}!")
        reproducibility_checks[alpha_key] = {
            "seed": tr_meta["effective_seed"],
            "sha256_run1": digest_1,
            "sha256_run2": digest_2,
            "exact_match": digest_1 == digest_2,
        }
        del tr_idx_repeat

        # Independent Dirichlet partitions for val and test shards (for client-like eval)
        va_idx, va_meta = dirichlet_partition_indices(
            y_val, num_clients, alpha, base_seed + val_offset, num_classes, min_eval, max_retries
        )
        te_idx, te_meta = dirichlet_partition_indices(
            y_test, num_clients, alpha, base_seed + test_offset, num_classes, min_eval, max_retries
        )

        # Save ONLY compact client index arrays (never duplicate X_train/val/test!)
        np.savez_compressed(alpha_dir / "client_train_indices.npz", **{f"client_{i}": tr_idx[i] for i in range(num_clients)})
        np.savez_compressed(alpha_dir / "client_val_indices.npz", **{f"client_{i}": va_idx[i] for i in range(num_clients)})
        np.savez_compressed(alpha_dir / "client_test_indices.npz", **{f"client_{i}": te_idx[i] for i in range(num_clients)})

        tr_stats = compute_partition_stats(y_train, tr_idx, class_names)
        va_stats = compute_partition_stats(y_val, va_idx, class_names)
        te_stats = compute_partition_stats(y_test, te_idx, class_names)

        meta = {
            "dataset_source": source,
            "data_dir": str(data_dir.relative_to(root)).replace("\\", "/"),
            "alpha": alpha,
            "num_clients": num_clients,
            "class_names": class_names,
            "train_partition_meta": tr_meta,
            "val_partition_meta": va_meta,
            "test_partition_meta": te_meta,
            "train_sha256": digest_1,
            "train": tr_stats,
            "val": va_stats,
            "test": te_stats,
        }
        (alpha_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        all_alpha_stats[alpha_key] = meta
        peak_rss = max(peak_rss, _get_rss_mb())
        print(
            f"  -> alpha={alpha_key}: sizes={tr_stats['client_sizes']}, "
            f"missing_slots={tr_stats['total_missing_class_slots']}, "
            f"mean_JS={tr_stats['mean_js_divergence']:.4f}, retries={tr_meta['retries_used']}"
        )

    saved_figs = _save_visualizations(all_alpha_stats, class_names, default_alpha, figures_dir)
    elapsed_s = round(time.perf_counter() - t_start, 2)

    summary_payload = {
        "dataset_source": source,
        "num_clients": num_clients,
        "default_alpha": default_alpha,
        "alphas": alphas,
        "class_names": class_names,
        "reproducibility": reproducibility_checks,
        "memory_usage": {
            "rss_start_mb": mem_start,
            "peak_rss_mb": peak_rss,
            "runtime_seconds": elapsed_s,
            "full_features_copied_to_ram": False,
        },
        "figures": [str(Path(p).relative_to(root)).replace("\\", "/") for p in saved_figs],
        "partitions": all_alpha_stats,
    }
    stats_path = reports_dir / "client_partition_stats.json"
    stats_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Build readable Markdown report
    md_lines = [
        "# FedGuard — Phase 3 Non-IID Client Partitioning Report",
        "",
        f"- **Dataset source**: `{source}` (`{data_dir.relative_to(root)}`)",
        f"- **Number of clients**: {num_clients}",
        f"- **Default alpha**: `{default_alpha}`",
        f"- **Generated alphas**: {', '.join(f'`{a}`' for a in alphas)}",
        f"- **Base seed**: `{base_seed}` (val offset `+{val_offset}`, test offset `+{test_offset}`)",
        f"- **Full dataset copied into RAM**: **No** (index-based access over `mmap_mode='r'`)",
        f"- **Peak process RSS**: {peak_rss:.2f} MiB",
        f"- **Runtime**: {elapsed_s:.2f} s",
        "",
        "## 1. Alpha Heterogeneity Comparison (Training Split)",
        "",
        "| Alpha | Client Sizes | Size CV | Mean JS Div. | Mean TV Dist. | Missing Class Slots | Retries | Reproducible |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for a in sorted(alphas, reverse=True):
        ak = str(a)
        tr = all_alpha_stats[ak]["train"]
        rm = all_alpha_stats[ak]["train_partition_meta"]["retries_used"]
        rep = "Yes" if reproducibility_checks[ak]["exact_match"] else "No"
        md_lines.append(
            f"| `{ak}` | `{tr['client_sizes']}` | {tr['client_size_cv']:.4f} | "
            f"{tr['mean_js_divergence']:.4f} | {tr['mean_tv_distance']:.4f} | "
            f"{tr['total_missing_class_slots']} | {rm} | {rep} |"
        )

    md_lines.extend(["", "## 2. Per-Alpha Training Split Details"])
    for a in sorted(alphas, reverse=True):
        ak = str(a)
        tr = all_alpha_stats[ak]["train"]
        md_lines.extend(
            [
                "",
                f"### Alpha = `{ak}`",
                "",
                "#### Client Class Counts",
                "",
                "| Client | Total | " + " | ".join(class_names) + " | Missing Classes |",
                "|---|---:|" + "---:|" * len(class_names) + "---|",
            ]
        )
        for c in tr["per_client"]:
            row_vals = " | ".join(f"{c['class_counts'][cn]:,}" for cn in class_names)
            miss_str = ", ".join(c["missing_classes"]) if c["missing_classes"] else "None"
            md_lines.append(f"| `client_{c['client_id']}` | {c['total_samples']:,} | {row_vals} | {miss_str} |")

        md_lines.extend(
            [
                "",
                "#### Client Class Composition (%)",
                "",
                "| Client | " + " | ".join(class_names) + " | JS Div. vs Global |",
                "|---|" + "---:|" * len(class_names) + "---:|",
            ]
        )
        for c in tr["per_client"]:
            pct_vals = " | ".join(f"{c['class_percentages'][cn]:.2f}%" for cn in class_names)
            md_lines.append(f"| `client_{c['client_id']}` | {pct_vals} | {c['js_divergence_vs_global']:.4f} |")

        md_lines.extend(
            [
                "",
                "#### Share of Each Global Class Assigned to Each Client (%)",
                "",
                "| Class | " + " | ".join(f"client_{cid}" for cid in range(num_clients)) + " |",
                "|---|" + "---:|" * num_clients,
            ]
        )
        for cn in class_names:
            shares = " | ".join(f"{tr['class_share_by_client_pct'][cn][f'client_{cid}']:.2f}%" for cid in range(num_clients))
            md_lines.append(f"| `{cn}` | {shares} |")

    md_lines.extend(["", "## 3. Reproducibility Verification (SHA-256)", ""])
    for a in sorted(alphas, reverse=True):
        ak = str(a)
        rc = reproducibility_checks[ak]
        md_lines.append(f"- **α = `{ak}`** (effective seed `{rc['seed']}`): exact match = `{rc['exact_match']}`, SHA-256 = `{rc['sha256_run1']}`")

    md_lines.extend(["", "## 4. Generated Visualizations", ""])
    for fig_rel in summary_payload["figures"]:
        md_lines.append(f"- `{fig_rel}`")

    report_path = reports_dir / "client_partition_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[Phase 3] Done in {elapsed_s:.2f}s. Reports saved to {report_path} and {stats_path}")
    return summary_payload
