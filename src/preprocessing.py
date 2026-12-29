"""FedGuard Phase 2: Memory-efficient data cleaning, deduplication, splitting, and scaling."""

from __future__ import annotations

import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Regex to normalize dash / U+FFFD characters inside Web Attack labels
_CORRUPT_DASH_RE = re.compile(r"[\ufffd\u2010-\u2015\u2212]+")
_MULTISPACE_RE = re.compile(r"\s+")


def normalize_raw_label(label: Any) -> str:
    """Normalize raw CICIDS2017 label strings (strip, fix U+FFFD/dash corruption, collapse spaces)."""
    if pd.isna(label):
        return "<NaN>"
    text = str(label).strip()
    text = _CORRUPT_DASH_RE.sub(" ", text)
    # Only replace spaced hyphen " - " (preserve FTP-Patator / SSH-Patator hyphens)
    text = text.replace(" - ", " ")
    text = _MULTISPACE_RE.sub(" ", text).strip()
    return text


def map_label_to_class(
    raw_label: Any,
    label_mapping: dict[str, str],
    excluded_labels: set[str],
) -> tuple[str | None, str]:
    """Map a raw label to a final class name or None if excluded.

    Returns (final_class_or_None, normalized_label).
    Raises ValueError on an unexpected/unmapped label.
    """
    norm = normalize_raw_label(raw_label)
    if norm in label_mapping:
        return label_mapping[norm], norm
    if norm in excluded_labels:
        return None, norm
    raise ValueError(f"Unmapped raw label encountered: raw={raw_label!r}, normalized={norm!r}")


class OrderedLabelEncoder:
    """Deterministic label encoder preserving a fixed class order (compatible with sklearn API)."""

    def __init__(self, classes: list[str]) -> None:
        if len(classes) != len(set(classes)):
            raise ValueError(f"Duplicate class names in OrderedLabelEncoder: {classes}")
        self.classes_ = np.array(classes, dtype=object)
        self._class_to_id = {c: idx for idx, c in enumerate(classes)}

    def transform(self, labels: list[str] | np.ndarray | pd.Series) -> np.ndarray:
        out = np.empty(len(labels), dtype=np.int8)
        for i, lbl in enumerate(labels):
            if lbl not in self._class_to_id:
                raise ValueError(f"Unknown class label: {lbl!r}")
            out[i] = self._class_to_id[lbl]
        return out

    def inverse_transform(self, ids: list[int] | np.ndarray) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= len(self.classes_)):
            raise ValueError(f"Class IDs out of range [0, {len(self.classes_) - 1}]: min={arr.min()}, max={arr.max()}")
        return self.classes_[arr]

    def to_mapping(self) -> dict[str, int]:
        return dict(self._class_to_id)


def _get_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _detect_encoding(csv_path: Path) -> str:
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with csv_path.open("rb") as f:
            while chunk := f.read(4 * 1024 * 1024):
                decoder.decode(chunk, final=False)
            decoder.decode(b"", final=True)
        return "utf-8"
    except UnicodeDecodeError:
        return "cp1252"


def clean_feature_chunk(
    df: pd.DataFrame,
    feature_columns: list[str],
    non_negative_columns: set[str],
    sentinel_neg_one_columns: set[str],
    stats: dict[str, Counter[str]] | None = None,
) -> np.ndarray:
    """Apply feature-specific cleaning rules and return float32 array in exact feature order.

    Rules:
      - Coerce to numeric float64 (invalid strings -> NaN).
      - Replace +inf and -inf with NaN.
      - For non_negative_columns: replace values < 0 with NaN (do not clip).
      - For sentinel_neg_one_columns: preserve -1.0; flag/replace values < -1.0 with NaN.
      - Cast to float32; replace any overflowed inf with NaN; normalize -0.0 to +0.0.
    """
    n_rows = len(df)
    n_cols = len(feature_columns)
    out = np.empty((n_rows, n_cols), dtype=np.float32)

    for j, col in enumerate(feature_columns):
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            arr = series.to_numpy(dtype=np.float64, copy=True)
        else:
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)

        nan_orig = int(np.isnan(arr).sum())
        pos_inf = int(np.isposinf(arr).sum())
        neg_inf = int(np.isneginf(arr).sum())
        if pos_inf or neg_inf:
            arr[~np.isfinite(arr)] = np.nan

        if stats is not None:
            if nan_orig:
                stats["raw_nan_replaced"][col] += nan_orig
            if pos_inf:
                stats["pos_inf_replaced"][col] += pos_inf
            if neg_inf:
                stats["neg_inf_replaced"][col] += neg_inf

        if col in non_negative_columns:
            neg_mask = (~np.isnan(arr)) & (arr < 0.0)
            neg_cnt = int(neg_mask.sum())
            if neg_cnt:
                arr[neg_mask] = np.nan
                if stats is not None:
                    stats["invalid_negative_to_nan"][col] += neg_cnt
        elif col in sentinel_neg_one_columns:
            sent_cnt = int(((~np.isnan(arr)) & (arr == -1.0)).sum())
            lt_neg1_mask = (~np.isnan(arr)) & (arr < -1.0)
            lt_neg1_cnt = int(lt_neg1_mask.sum())
            if lt_neg1_cnt:
                arr[lt_neg1_mask] = np.nan
            if stats is not None:
                if sent_cnt:
                    stats["sentinel_neg_one_preserved"][col] += sent_cnt
                if lt_neg1_cnt:
                    stats["invalid_lt_neg_one_to_nan"][col] += lt_neg1_cnt

        arr32 = arr.astype(np.float32, copy=False)
        overflow_mask = np.isinf(arr32)
        if overflow_mask.any():
            overflow_cnt = int(overflow_mask.sum())
            arr32[overflow_mask] = np.nan
            if stats is not None:
                stats["float32_overflow_to_nan"][col] += overflow_cnt

        # Normalize -0.0 to +0.0 for deterministic hashing
        arr32[arr32 == 0.0] = np.float32(0.0)
        out[:, j] = arr32

    return out


def hash_float32_matrix(X: np.ndarray) -> np.ndarray:
    """Compute deterministic 128-bit row hashes for a float32 array (NaN-canonical)."""
    # Canonicalize quiet NaN bit pattern and -0.0 -> +0.0 so bitwise hashing is exact
    arr = np.array(X, dtype=np.float32, copy=True)
    arr[arr == 0.0] = np.float32(0.0)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr[nan_mask] = np.float32(np.nan)
    # Build two salted 64-bit hashes via pandas (fast, vectorized, deterministic)
    df_tmp = pd.DataFrame(arr)
    h1 = pd.util.hash_pandas_object(df_tmp, index=False, hash_key="0123456789abcdef").to_numpy(dtype=np.uint64)
    h2 = pd.util.hash_pandas_object(df_tmp, index=False, hash_key="fedcba9876543210").to_numpy(dtype=np.uint64)
    out = np.empty(len(arr), dtype=[("h1", "<u8"), ("h2", "<u8")])
    out["h1"] = h1
    out["h2"] = h2
    return out


def _deduplicate_indices(hashes: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Return sorted indices to keep after exact feature deduplication.

    For duplicate feature vectors sharing the same label: keep first occurrence.
    For duplicate feature vectors with conflicting labels: drop ALL ambiguous occurrences
    so no contradictory label or cross-split duplicate leakage can occur.
    """
    n = len(hashes)
    if n == 0:
        return np.empty(0, dtype=np.int64), {
            "input_rows": 0,
            "unique_feature_vectors": 0,
            "same_label_duplicates_dropped": 0,
            "conflicting_feature_groups": 0,
            "conflicting_rows_dropped": 0,
            "kept_rows": 0,
        }

    order = np.argsort(hashes, kind="mergesort")
    h_sorted = hashes[order]
    y_sorted = labels[order]

    # Identify group start boundaries where hash changes
    same_as_prev = (h_sorted["h1"][1:] == h_sorted["h1"][:-1]) & (h_sorted["h2"][1:] == h_sorted["h2"][:-1])
    group_starts = np.concatenate(([0], np.flatnonzero(~same_as_prev) + 1))
    group_ends = np.concatenate((group_starts[1:], [n]))

    keep_sorted_positions: list[int] = []
    same_label_dups_dropped = 0
    conflicting_groups = 0
    conflicting_rows_dropped = 0

    for start, end in zip(group_starts, group_ends):
        if end - start == 1:
            keep_sorted_positions.append(int(start))
            continue
        grp_labels = y_sorted[start:end]
        if np.all(grp_labels == grp_labels[0]):
            keep_sorted_positions.append(int(start))
            same_label_dups_dropped += int(end - start - 1)
        else:
            conflicting_groups += 1
            conflicting_rows_dropped += int(end - start)

    keep_idx = np.sort(order[np.asarray(keep_sorted_positions, dtype=np.int64)])
    dedup_stats = {
        "input_rows": int(n),
        "unique_feature_vectors": int(len(group_starts)),
        "same_label_duplicates_dropped": int(same_label_dups_dropped),
        "conflicting_feature_groups": int(conflicting_groups),
        "conflicting_rows_dropped": int(conflicting_rows_dropped),
        "kept_rows": int(len(keep_idx)),
    }
    return keep_idx, dedup_stats


def _fit_median_imputer_from_mmap(
    X_mmap: np.ndarray,
    train_idx: np.ndarray,
    feature_columns: list[str],
) -> SimpleImputer:
    """Compute exact column-wise median on training indices only (low RAM) and return fitted SimpleImputer."""
    n_features = X_mmap.shape[1]
    medians = np.empty(n_features, dtype=np.float64)
    for j in range(n_features):
        col = X_mmap[train_idx, j].astype(np.float64, copy=False)
        fin = col[~np.isnan(col)]
        if fin.size == 0:
            raise ValueError(f"Feature {feature_columns[j]!r} is entirely NaN on training split.")
        medians[j] = float(np.median(fin))
        del col, fin

    imputer = SimpleImputer(strategy="median")
    # Fit on a tiny valid dummy row to populate all internal sklearn validation state,
    # then install the exact full-training medians.
    dummy = np.tile(medians.reshape(1, -1), (2, 1))
    imputer.fit(dummy)
    imputer.statistics_ = medians.copy()
    imputer.n_features_in_ = n_features
    return imputer


def _fit_scaler_incremental(
    X_mmap: np.ndarray,
    train_idx: np.ndarray,
    imputer: SimpleImputer,
    chunk_size: int,
) -> StandardScaler:
    """Fit sklearn StandardScaler strictly on training indices using chunked partial_fit."""
    scaler = StandardScaler()
    medians = imputer.statistics_.astype(np.float64, copy=False)
    for start in range(0, len(train_idx), chunk_size):
        idx_chunk = train_idx[start : start + chunk_size]
        chunk = X_mmap[idx_chunk].astype(np.float64, copy=True)
        nan_mask = np.isnan(chunk)
        if nan_mask.any():
            chunk[nan_mask] = np.broadcast_to(medians, chunk.shape)[nan_mask]
        scaler.partial_fit(chunk)
        del chunk, nan_mask
    return scaler


def _write_transformed_split(
    X_src_mmap: np.ndarray,
    y_src: np.ndarray,
    split_idx: np.ndarray,
    out_x_path: Path,
    out_y_path: Path,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    chunk_size: int,
) -> None:
    """Transform a split chunk-by-chunk into float32 .npy memmap and int8 label .npy."""
    n_rows = len(split_idx)
    n_cols = X_src_mmap.shape[1]
    medians = imputer.statistics_.astype(np.float64, copy=False)
    mean = scaler.mean_.astype(np.float64, copy=False)
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64, copy=False)

    X_out = np.lib.format.open_memmap(out_x_path, mode="w+", dtype=np.float32, shape=(n_rows, n_cols))
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        idx_chunk = split_idx[start:end]
        chunk = X_src_mmap[idx_chunk].astype(np.float64, copy=True)
        nan_mask = np.isnan(chunk)
        if nan_mask.any():
            chunk[nan_mask] = np.broadcast_to(medians, chunk.shape)[nan_mask]
        chunk = (chunk - mean) / scale
        X_out[start:end] = chunk.astype(np.float32, copy=False)
        del chunk, nan_mask
    X_out.flush()
    del X_out

    y_out = y_src[split_idx].astype(np.int8, copy=True)
    np.save(out_y_path, y_out)


def _allocate_stratified_subset(
    counts: np.ndarray,
    target_total: int,
    min_per_class: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute per-class sample counts summing to target_total (capped at available)."""
    total_avail = int(counts.sum())
    if target_total >= total_avail:
        return counts.copy()

    n_classes = len(counts)
    alloc = np.zeros(n_classes, dtype=np.int64)

    # First ensure minority classes get up to min_per_class (if available)
    for c in range(n_classes):
        prop = counts[c] * (target_total / total_avail)
        floor_target = min(int(counts[c]), min_per_class)
        alloc[c] = min(int(counts[c]), max(int(round(prop)), floor_target))

    # Adjust downward or upward to match target_total exactly
    diff = int(alloc.sum()) - target_total
    if diff > 0:
        # Reduce from classes above min_per_class (largest headroom first)
        while diff > 0:
            headroom = np.array([max(0, int(alloc[c]) - min(int(counts[c]), min_per_class)) for c in range(n_classes)])
            if headroom.sum() == 0:
                # Fallback: reduce from largest allocated classes
                c = int(np.argmax(alloc))
                step = min(diff, int(alloc[c]) - 1)
                if step <= 0:
                    break
                alloc[c] -= step
                diff -= step
            else:
                weights = headroom / headroom.sum()
                reduce = np.minimum(headroom, np.floor(weights * diff).astype(np.int64))
                if reduce.sum() == 0:
                    c = int(np.argmax(headroom))
                    alloc[c] -= 1
                    diff -= 1
                else:
                    alloc -= reduce
                    diff -= int(reduce.sum())
    elif diff < 0:
        rem = -diff
        while rem > 0:
            spare = counts - alloc
            if spare.sum() == 0:
                break
            weights = spare / spare.sum()
            add = np.minimum(spare, np.floor(weights * rem).astype(np.int64))
            if add.sum() == 0:
                c = int(np.argmax(spare))
                alloc[c] += 1
                rem -= 1
            else:
                alloc += add
                rem -= int(add.sum())

    # Final sanity tie-check (unused rng kept for signature stability)
    _ = rng
    return alloc


def _build_dev_subsets(
    processed_dir: Path,
    subsets_dir: Path,
    subsets_cfg: list[dict[str, Any]],
    splits_cfg: dict[str, float],
    final_classes: list[str],
    seed: int,
) -> dict[str, Any]:
    """Build stratified development subsets strictly from the already-split train/val/test arrays."""
    subsets_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_classes = len(final_classes)

    split_names = ("train", "val", "test")
    ratios = {
        "train": float(splits_cfg["train_ratio"]),
        "val": float(splits_cfg["val_ratio"]),
        "test": float(splits_cfg["test_ratio"]),
    }

    y_splits = {s: np.load(processed_dir / f"y_{s}.npy") for s in split_names}
    X_splits = {s: np.load(processed_dir / f"X_{s}.npy", mmap_mode="r") for s in split_names}

    class_counts_by_split = {
        s: np.bincount(y_splits[s].astype(np.int64), minlength=n_classes) for s in split_names
    }
    total_counts = sum(class_counts_by_split[s] for s in split_names)

    subset_summaries: dict[str, Any] = {}
    for cfg in subsets_cfg:
        name = cfg["name"]
        target_total = int(cfg["total_samples"])
        min_total = int(cfg.get("min_class_samples_total", 1000))
        out_dir = subsets_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        target_per_class_total = _allocate_stratified_subset(total_counts, target_total, min_total, rng)

        selected_indices: dict[str, np.ndarray] = {}
        split_counts_report: dict[str, dict[str, int]] = {}
        for s in split_names:
            idxs_list: list[np.ndarray] = []
            cls_report: dict[str, int] = {}
            for c in range(n_classes):
                avail_idx = np.flatnonzero(y_splits[s] == c)
                n_avail = len(avail_idx)
                n_take_desired = int(round(target_per_class_total[c] * ratios[s]))
                # Ensure minority classes keep at least 1 sample in each split when available
                n_take = min(n_avail, max(1 if n_avail > 0 else 0, n_take_desired))
                chosen = rng.choice(avail_idx, size=n_take, replace=False)
                chosen.sort()
                idxs_list.append(chosen)
                cls_report[final_classes[c]] = int(n_take)

            split_idx = np.concatenate(idxs_list)
            rng.shuffle(split_idx)
            selected_indices[s] = split_idx
            split_counts_report[s] = cls_report

            np.save(out_dir / f"X_{s}.npy", np.asarray(X_splits[s][split_idx], dtype=np.float32))
            np.save(out_dir / f"y_{s}.npy", np.asarray(y_splits[s][split_idx], dtype=np.int8))

        np.savez_compressed(
            out_dir / "indices.npz",
            train=selected_indices["train"],
            val=selected_indices["val"],
            test=selected_indices["test"],
        )

        meta = {
            "name": name,
            "requested_total_samples": target_total,
            "min_class_samples_total": min_total,
            "actual_total_samples": int(sum(len(v) for v in selected_indices.values())),
            "split_sizes": {s: int(len(selected_indices[s])) for s in split_names},
            "class_counts_by_split": split_counts_report,
            "class_counts_total": {
                final_classes[c]: int(sum(split_counts_report[s][final_classes[c]] for s in split_names))
                for c in range(n_classes)
            },
            "seed": seed,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        subset_summaries[name] = meta

    return subset_summaries


def transform_inference_df(
    df: pd.DataFrame,
    artifacts_dir: Path,
    drop_label_if_present: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate and transform an uploaded CSV DataFrame using saved Phase 2 artifacts.

    Never exposes label columns as prediction inputs.
    """
    feature_cfg = json.loads((artifacts_dir / "feature_config.json").read_text(encoding="utf-8"))
    feature_columns: list[str] = feature_cfg["feature_columns"]
    non_neg = set(feature_cfg["cleaning_rules"]["non_negative_columns"])
    sent_neg1 = set(feature_cfg["cleaning_rules"]["sentinel_neg_one_columns"])
    label_col = feature_cfg["label_column"]

    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    had_label = False
    if label_col in work.columns and drop_label_if_present:
        had_label = True
        work = work.drop(columns=[label_col])

    # Drop known duplicate column if present
    for dup_col in feature_cfg["dropped_columns"]["duplicate_columns"]:
        if dup_col in work.columns:
            work = work.drop(columns=[dup_col])

    missing = [c for c in feature_columns if c not in work.columns]
    if missing:
        raise ValueError(f"Missing required feature columns ({len(missing)}): {missing[:10]}")

    extra = [c for c in work.columns if c not in feature_columns]
    work = work[feature_columns]

    stats: dict[str, Counter[str]] = {
        "raw_nan_replaced": Counter(),
        "pos_inf_replaced": Counter(),
        "neg_inf_replaced": Counter(),
        "invalid_negative_to_nan": Counter(),
        "sentinel_neg_one_preserved": Counter(),
        "invalid_lt_neg_one_to_nan": Counter(),
        "float32_overflow_to_nan": Counter(),
    }
    X_clean = clean_feature_chunk(work, feature_columns, non_neg, sent_neg1, stats=stats)

    imputer: SimpleImputer = joblib.load(artifacts_dir / "imputer.joblib")
    scaler: StandardScaler = joblib.load(artifacts_dir / "scaler.joblib")

    X_imp = imputer.transform(X_clean.astype(np.float64, copy=False))
    X_scaled = scaler.transform(X_imp).astype(np.float32, copy=False)

    info = {
        "num_rows": int(len(X_scaled)),
        "num_features": int(X_scaled.shape[1]),
        "had_label_column_removed": had_label,
        "extra_columns_ignored": extra,
        "cleaning_stats": {k: dict(v) for k, v in stats.items() if v},
    }
    return X_scaled, info


def run_preprocessing_pipeline(config_path: Path) -> dict[str, Any]:
    """Execute the complete Phase 2 preprocessing pipeline from config.yaml."""
    t_start = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.resolve().parent

    seed = int(cfg["project"]["seed"])
    raw_dir = root / cfg["paths"]["raw_data_dir"]
    processed_dir = root / cfg["paths"]["processed_data_dir"]
    artifacts_dir = root / cfg["paths"]["artifacts_dir"]
    subsets_dir = root / cfg["paths"]["subsets_dir"]
    reports_dir = root / cfg["paths"]["reports_dir"]

    for d in (processed_dir, artifacts_dir, subsets_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    pp = cfg["preprocessing"]
    chunk_size = int(pp["chunk_size"])
    label_col = str(pp["label_column"])
    final_classes: list[str] = list(pp["final_classes"])
    label_mapping: dict[str, str] = dict(pp["label_mapping"])
    excluded_labels: set[str] = set(pp["excluded_labels"])
    duplicate_cols_to_drop: set[str] = set(pp["duplicate_columns_to_drop"])
    constant_cols_to_drop: set[str] = set(pp["constant_columns_to_drop"])
    drop_dest_port = bool(pp.get("drop_destination_port", False))
    dest_port_col = str(pp.get("destination_port_column", "Destination Port"))
    non_neg_cols: set[str] = set(pp["non_negative_columns"])
    sent_neg1_cols: set[str] = set(pp["sentinel_neg_one_columns"])
    splits_cfg = pp["splits"]
    train_ratio = float(splits_cfg["train_ratio"])
    val_ratio = float(splits_cfg["val_ratio"])
    test_ratio = float(splits_cfg["test_ratio"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")

    encoder = OrderedLabelEncoder(final_classes)
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    memory_log: list[dict[str, Any]] = [{"stage": "start", "rss_mb": _get_rss_mb()}]
    peak_rss_mb = memory_log[0]["rss_mb"]

    def _track_mem(stage: str) -> None:
        nonlocal peak_rss_mb
        rss = _get_rss_mb()
        peak_rss_mb = max(peak_rss_mb, rss)
        memory_log.append({"stage": stage, "rss_mb": rss, "elapsed_s": round(time.perf_counter() - t_start, 2)})

    # Determine canonical feature list from first CSV header
    first_enc = _detect_encoding(csv_files[0])
    sample_df = pd.read_csv(csv_files[0], nrows=5, encoding=first_enc)
    all_cols_stripped = [c.strip() for c in sample_df.columns]
    cols_to_drop = duplicate_cols_to_drop | constant_cols_to_drop | {label_col}
    if drop_dest_port:
        cols_to_drop.add(dest_port_col)
    feature_columns = [c for c in all_cols_stripped if c not in cols_to_drop]
    n_features = len(feature_columns)

    # First count total rows to allocate exact staging memmap (fast line-count scan)
    print("[Phase 2] Counting total rows across raw CSV files...")
    total_raw_rows = 0
    for csv_path in csv_files:
        with csv_path.open("rb") as f:
            total_raw_rows += sum(1 for _ in f) - 1  # subtract header
    print(f"  Estimated raw data rows: {total_raw_rows:,}, kept features: {n_features}")

    staging_x_path = processed_dir / "_staging_clean_unscaled.dat"
    X_stage = np.memmap(staging_x_path, mode="w+", dtype=np.float32, shape=(total_raw_rows, n_features))
    y_stage = np.empty(total_raw_rows, dtype=np.int8)
    hash_chunks: list[np.ndarray] = []

    raw_label_counts: Counter[str] = Counter()
    normalized_label_counts: Counter[str] = Counter()
    excluded_label_counts: Counter[str] = Counter()
    mapped_pre_dedup_counts: Counter[str] = Counter()
    dup_col_mismatches = 0
    dup_col_checked = 0
    write_pos = 0
    actual_raw_rows_read = 0

    cleaning_stats: dict[str, Counter[str]] = {
        "raw_nan_replaced": Counter(),
        "pos_inf_replaced": Counter(),
        "neg_inf_replaced": Counter(),
        "invalid_negative_to_nan": Counter(),
        "sentinel_neg_one_preserved": Counter(),
        "invalid_lt_neg_one_to_nan": Counter(),
        "float32_overflow_to_nan": Counter(),
    }

    print("[Phase 2] Pass 1: Cleaning, label mapping, staging to float32 memmap, and hashing...")
    for csv_path in csv_files:
        enc = _detect_encoding(csv_path)
        print(f"  Reading {csv_path.name} ({enc})...")
        reader = pd.read_csv(csv_path, chunksize=chunk_size, encoding=enc, low_memory=False)
        for chunk in reader:
            chunk.columns = [c.strip() for c in chunk.columns]
            actual_raw_rows_read += len(chunk)

            # Verify duplicate column Fwd Header Length.1 == Fwd Header Length
            if "Fwd Header Length" in chunk.columns and "Fwd Header Length.1" in chunk.columns:
                a = pd.to_numeric(chunk["Fwd Header Length"], errors="coerce").to_numpy()
                b = pd.to_numeric(chunk["Fwd Header Length.1"], errors="coerce").to_numpy()
                eq = np.array_equal(a, b, equal_nan=True)
                dup_col_checked += len(chunk)
                if not eq:
                    mismatch = int((~(np.isclose(a, b, equal_nan=True))).sum())
                    dup_col_mismatches += mismatch

            lbl_raw_series = chunk[label_col]
            keep_positions: list[int] = []
            mapped_ids: list[int] = []

            for i, raw_lbl in enumerate(lbl_raw_series):
                raw_key = "<NaN>" if pd.isna(raw_lbl) else str(raw_lbl)
                raw_label_counts[raw_key] += 1
                final_cls, norm_lbl = map_label_to_class(raw_lbl, label_mapping, excluded_labels)
                normalized_label_counts[norm_lbl] += 1
                if final_cls is None:
                    excluded_label_counts[norm_lbl] += 1
                else:
                    keep_positions.append(i)
                    mapped_pre_dedup_counts[final_cls] += 1
                    mapped_ids.append(encoder._class_to_id[final_cls])

            if not keep_positions:
                continue

            if len(keep_positions) != len(chunk):
                sub_df = chunk.iloc[keep_positions]
            else:
                sub_df = chunk

            X_clean = clean_feature_chunk(
                sub_df,
                feature_columns=feature_columns,
                non_negative_columns=non_neg_cols,
                sentinel_neg_one_columns=sent_neg1_cols,
                stats=cleaning_stats,
            )
            n_keep = len(X_clean)
            if write_pos + n_keep > X_stage.shape[0]:
                raise RuntimeError("Staging memmap overflowed (line count underestimated).")

            X_stage[write_pos : write_pos + n_keep] = X_clean
            y_stage[write_pos : write_pos + n_keep] = np.asarray(mapped_ids, dtype=np.int8)
            hash_chunks.append(hash_float32_matrix(X_clean))
            write_pos += n_keep
            del X_clean, sub_df

        gc.collect()
    _track_mem("after_pass1_staging")
    X_stage.flush()

    print(f"  Actual raw rows read: {actual_raw_rows_read:,}")
    print(f"  Rows after excluding 3 ultra-rare classes: {write_pos:,}")
    print(f"  Fwd Header Length vs .1 mismatches: {dup_col_mismatches:,} / {dup_col_checked:,}")

    # Concatenate hashes and deduplicate
    print("[Phase 2] Deduplicating exact cleaned feature vectors (128-bit hash)...")
    all_hashes = np.concatenate(hash_chunks)
    del hash_chunks
    y_active = y_stage[:write_pos]

    if bool(pp.get("deduplicate", True)):
        keep_idx, dedup_stats = _deduplicate_indices(all_hashes, y_active)
    else:
        keep_idx = np.arange(write_pos, dtype=np.int64)
        dedup_stats = {
            "input_rows": int(write_pos),
            "unique_feature_vectors": int(write_pos),
            "same_label_duplicates_dropped": 0,
            "conflicting_feature_groups": 0,
            "conflicting_rows_dropped": 0,
            "kept_rows": int(write_pos),
        }
    del all_hashes
    gc.collect()
    _track_mem("after_deduplication")

    print(f"  Dedup stats: {dedup_stats}")

    y_dedup = y_active[keep_idx].copy()
    del y_stage, y_active

    # Check minimum class availability after deduplication
    post_dedup_counts = np.bincount(y_dedup.astype(np.int64), minlength=len(final_classes))
    post_dedup_dict = {final_classes[i]: int(post_dedup_counts[i]) for i in range(len(final_classes))}
    print(f"  Post-deduplication class counts: {post_dedup_dict}")

    min_req = int(pp.get("min_samples_per_class", 500))
    for cls_name, cnt in post_dedup_dict.items():
        if cnt < min_req:
            raise ValueError(f"Class {cls_name!r} has only {cnt} samples after deduplication (min required: {min_req}).")

    # Stratified split on deduplicated indices (values index directly into X_stage!)
    print("[Phase 2] Performing stratified train / validation / test split...")
    rel_train_val, rel_test = train_test_split(
        np.arange(len(y_dedup), dtype=np.int64),
        test_size=test_ratio,
        stratify=y_dedup,
        random_state=seed,
    )
    val_frac_of_tv = val_ratio / (train_ratio + val_ratio)
    rel_train, rel_val = train_test_split(
        rel_train_val,
        test_size=val_frac_of_tv,
        stratify=y_dedup[rel_train_val],
        random_state=seed,
    )
    del rel_train_val

    # Sort staging indices for sequential-friendly disk reads during imputation/scaling
    train_stage_idx = np.sort(keep_idx[rel_train])
    val_stage_idx = np.sort(keep_idx[rel_val])
    test_stage_idx = np.sort(keep_idx[rel_test])

    # Keep y arrays aligned with the sorted stage indices!
    y_by_stage = np.empty(total_raw_rows, dtype=np.int8)
    y_by_stage[keep_idx] = y_dedup
    del y_dedup, keep_idx, rel_train, rel_val, rel_test
    _track_mem("after_split")

    # Fit imputer STRICTLY on training partition
    print("[Phase 2] Fitting median imputer strictly on training split (column-wise, low RAM)...")
    imputer = _fit_median_imputer_from_mmap(X_stage, train_stage_idx, feature_columns)
    _track_mem("after_imputer_fit")

    # Fit StandardScaler STRICTLY on training partition via incremental partial_fit
    print("[Phase 2] Fitting StandardScaler strictly on training split (chunked partial_fit)...")
    scaler = _fit_scaler_incremental(X_stage, train_stage_idx, imputer, chunk_size=chunk_size)
    _track_mem("after_scaler_fit")

    # Check if any feature had zero variance on training split
    zero_var_train = [feature_columns[i] for i, v in enumerate(scaler.var_) if v == 0.0]

    # Save fitted preprocessing artifacts
    joblib.dump(imputer, artifacts_dir / "imputer.joblib")
    joblib.dump(scaler, artifacts_dir / "scaler.joblib")
    joblib.dump(encoder, artifacts_dir / "label_encoder.joblib")

    # Write final scaled float32 memmap splits and int8 labels
    print("[Phase 2] Writing scaled float32 memmap arrays for train / val / test...")
    for split_name, stage_idx in (
        ("train", train_stage_idx),
        ("val", val_stage_idx),
        ("test", test_stage_idx),
    ):
        _write_transformed_split(
            X_src_mmap=X_stage,
            y_src=y_by_stage,
            split_idx=stage_idx,
            out_x_path=processed_dir / f"X_{split_name}.npy",
            out_y_path=processed_dir / f"y_{split_name}.npy",
            imputer=imputer,
            scaler=scaler,
            chunk_size=chunk_size,
        )
        print(f"  Saved X_{split_name}.npy and y_{split_name}.npy ({len(stage_idx):,} rows)")

    # Save split counts before releasing stage indices
    split_class_counts = {}
    for split_name, stage_idx in (
        ("train", train_stage_idx),
        ("val", val_stage_idx),
        ("test", test_stage_idx),
    ):
        bc = np.bincount(y_by_stage[stage_idx].astype(np.int64), minlength=len(final_classes))
        split_class_counts[split_name] = {final_classes[i]: int(bc[i]) for i in range(len(final_classes))}

    split_sizes = {
        "train": int(len(train_stage_idx)),
        "val": int(len(val_stage_idx)),
        "test": int(len(test_stage_idx)),
    }

    # Close and remove temporary staging memmap to free disk space
    del X_stage, y_by_stage, train_stage_idx, val_stage_idx, test_stage_idx
    gc.collect()
    if staging_x_path.exists():
        staging_x_path.unlink()
    _track_mem("after_writing_splits")

    # Remove rare post-imputation/post-scaling float32 hash collisions across splits
    # (e.g., rows with NaN imputed to exact train median matching another valid row).
    # X_train is NEVER modified here so imputer/scaler fit strictly on X_train remains exact.
    post_scale_collisions = {"val_removed_vs_train": 0, "test_removed_vs_train_val": 0}
    if bool(pp.get("deduplicate", True)):
        print("[Phase 2] Checking post-imputation/scaling cross-split collisions...")

        def _hash_npy(path: Path) -> np.ndarray:
            arr = np.load(path, mmap_mode="r")
            parts = [
                hash_float32_matrix(arr[s : s + chunk_size])
                for s in range(0, arr.shape[0], chunk_size)
            ]
            return np.concatenate(parts)

        def _filter_split_against_seen(split_name: str, seen_sorted: np.ndarray) -> tuple[int, np.ndarray]:
            x_path = processed_dir / f"X_{split_name}.npy"
            y_path = processed_dir / f"y_{split_name}.npy"
            h = _hash_npy(x_path)
            in_seen = np.isin(h, seen_sorted)
            n_removed = int(in_seen.sum())
            if n_removed > 0:
                keep = np.flatnonzero(~in_seen)
                X_cur = np.load(x_path, mmap_mode="r")
                y_cur = np.load(y_path)
                tmp_x = processed_dir / f"_tmp_X_{split_name}.npy"
                X_new = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32, shape=(len(keep), n_features))
                for s in range(0, len(keep), chunk_size):
                    e = min(s + chunk_size, len(keep))
                    X_new[s:e] = X_cur[keep[s:e]]
                X_new.flush()
                del X_new, X_cur
                gc.collect()
                tmp_x.replace(x_path)
                np.save(y_path, y_cur[keep].astype(np.int8, copy=True))
                h = h[keep]
            return n_removed, np.unique(h)

        h_train_unique = np.unique(_hash_npy(processed_dir / "X_train.npy"))
        n_val_rm, h_val_unique = _filter_split_against_seen("val", h_train_unique)
        seen_tv = np.unique(np.concatenate([h_train_unique, h_val_unique]))
        del h_train_unique, h_val_unique
        n_test_rm, _ = _filter_split_against_seen("test", seen_tv)
        del seen_tv
        gc.collect()

        post_scale_collisions["val_removed_vs_train"] = n_val_rm
        post_scale_collisions["test_removed_vs_train_val"] = n_test_rm
        print(f"  Post-scaling collisions removed: val={n_val_rm}, test={n_test_rm}")

        # Recompute split sizes and class counts after collision removal
        for split_name in ("train", "val", "test"):
            y_s = np.load(processed_dir / f"y_{split_name}.npy")
            split_sizes[split_name] = int(len(y_s))
            bc = np.bincount(y_s.astype(np.int64), minlength=len(final_classes))
            split_class_counts[split_name] = {final_classes[i]: int(bc[i]) for i in range(len(final_classes))}
        post_dedup_dict = {
            c: int(sum(split_class_counts[s][c] for s in ("train", "val", "test")))
            for c in final_classes
        }

    # Build configurable stratified development subsets strictly from final splits
    print("[Phase 2] Building stratified development subsets...")
    subsets_summary = _build_dev_subsets(
        processed_dir=processed_dir,
        subsets_dir=subsets_dir,
        subsets_cfg=list(pp.get("subsets", [])),
        splits_cfg=splits_cfg,
        final_classes=final_classes,
        seed=seed,
    )
    _track_mem("after_subsets")

    # Save metadata / configuration artifacts
    feature_config = {
        "num_features": n_features,
        "feature_columns": feature_columns,
        "label_column": label_col,
        "drop_destination_port": drop_dest_port,
        "destination_port_column": dest_port_col,
        "destination_port_index": feature_columns.index(dest_port_col) if dest_port_col in feature_columns else None,
        "ablation_feature_columns_no_dest_port": [c for c in feature_columns if c != dest_port_col],
        "dropped_columns": {
            "duplicate_columns": sorted(duplicate_cols_to_drop),
            "constant_columns": sorted(constant_cols_to_drop),
            "destination_port_dropped": drop_dest_port,
        },
        "cleaning_rules": {
            "non_negative_columns": sorted(non_neg_cols),
            "sentinel_neg_one_columns": sorted(sent_neg1_cols),
            "inf_handling": "replace +inf and -inf with NaN",
            "imputation": "SimpleImputer(strategy='median') fitted on train split only",
            "scaling": "StandardScaler fitted via partial_fit on train split only",
            "dtype": "float32",
        },
        "fwd_header_length_duplicate_check": {
            "rows_checked": int(dup_col_checked),
            "mismatches": int(dup_col_mismatches),
        },
        "zero_variance_features_in_train": zero_var_train,
    }
    (artifacts_dir / "feature_config.json").write_text(json.dumps(feature_config, indent=2), encoding="utf-8")
    (artifacts_dir / "feature_list.json").write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")

    label_mapping_artifact = {
        "final_classes": final_classes,
        "class_to_id": encoder.to_mapping(),
        "id_to_class": {str(i): c for i, c in enumerate(final_classes)},
        "raw_to_final_mapping": label_mapping,
        "excluded_labels": sorted(excluded_labels),
        "raw_label_counts": dict(raw_label_counts.most_common()),
        "normalized_label_counts": dict(normalized_label_counts.most_common()),
        "excluded_label_counts": dict(excluded_label_counts.most_common()),
    }
    (artifacts_dir / "label_mapping.json").write_text(
        json.dumps(label_mapping_artifact, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    split_metadata = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "sizes": split_sizes,
        "total_deduplicated_rows": int(sum(split_sizes.values())),
        "fitted_exclusively_on": "train",
        "imputer_n_samples_fit": split_sizes["train"],
        "scaler_n_samples_seen": int(scaler.n_samples_seen_[0]) if hasattr(scaler.n_samples_seen_, "__len__") else int(scaler.n_samples_seen_),
        "deduplication": dedup_stats,
        "post_scaling_cross_split_collisions_removed": post_scale_collisions,
        "subsets": subsets_summary,
    }
    (artifacts_dir / "split_metadata.json").write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")

    class_dist = {
        "pre_dedup_mapped": dict(mapped_pre_dedup_counts.most_common()),
        "post_dedup_total": post_dedup_dict,
        "by_split": split_class_counts,
        "excluded": dict(excluded_label_counts.most_common()),
        "subsets": {k: v["class_counts_total"] for k, v in subsets_summary.items()},
    }
    (reports_dir / "class_distribution.json").write_text(json.dumps(class_dist, indent=2), encoding="utf-8")

    # Disk footprint calculation
    def _file_mb(path: Path) -> float:
        return round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else 0.0

    disk_usage = {
        "X_train.npy_mb": _file_mb(processed_dir / "X_train.npy"),
        "X_val.npy_mb": _file_mb(processed_dir / "X_val.npy"),
        "X_test.npy_mb": _file_mb(processed_dir / "X_test.npy"),
        "y_train.npy_mb": _file_mb(processed_dir / "y_train.npy"),
        "y_val.npy_mb": _file_mb(processed_dir / "y_val.npy"),
        "y_test.npy_mb": _file_mb(processed_dir / "y_test.npy"),
    }
    for name in subsets_summary:
        sdir = subsets_dir / name
        disk_usage[f"subset_{name}_total_mb"] = round(
            sum(p.stat().st_size for p in sdir.glob("*") if p.is_file()) / (1024 * 1024), 2
        )

    total_elapsed = round(time.perf_counter() - t_start, 2)
    memory_report = {
        "system_total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "peak_process_rss_mb": peak_rss_mb,
        "total_runtime_seconds": total_elapsed,
        "stages": memory_log,
        "disk_usage_mb": disk_usage,
    }
    (reports_dir / "memory_usage_report.json").write_text(json.dumps(memory_report, indent=2), encoding="utf-8")

    # Human-readable Markdown preprocessing report
    md_lines = [
        "# FedGuard — Phase 2 Preprocessing Report",
        "",
        "## 1. Pipeline Summary",
        "",
        f"- **Raw CSV rows read**: {actual_raw_rows_read:,}",
        f"- **Excluded ultra-rare class rows**: {sum(excluded_label_counts.values()):,}",
        f"- **Rows after class filtering**: {dedup_stats['input_rows']:,}",
        f"- **Unique cleaned feature vectors**: {dedup_stats['unique_feature_vectors']:,}",
        f"- **Same-label exact duplicates dropped**: {dedup_stats['same_label_duplicates_dropped']:,}",
        f"- **Conflicting-label feature groups dropped**: {dedup_stats['conflicting_feature_groups']:,} groups ({dedup_stats['conflicting_rows_dropped']:,} rows)",
        f"- **Post-imputation/scaling cross-split collisions removed**: val={post_scale_collisions['val_removed_vs_train']:,}, test={post_scale_collisions['test_removed_vs_train_val']:,}",
        f"- **Final deduplicated rows**: {split_metadata['total_deduplicated_rows']:,}",
        f"- **Final feature count**: {n_features} (`Destination Port` kept: {not drop_dest_port})",
        f"- **Train / Val / Test sizes**: {split_sizes['train']:,} / {split_sizes['val']:,} / {split_sizes['test']:,}",
        f"- **Runtime**: {total_elapsed:.2f} s",
        f"- **Peak process RSS**: {peak_rss_mb:.2f} MiB",
        "",
        "## 2. Final Class Mapping & Exclusions",
        "",
        "| Raw Label (Normalized) | Mapped Class | Status | Count |",
        "|---|---|---|---:|",
    ]
    for norm_lbl, cnt in normalized_label_counts.most_common():
        if norm_lbl in label_mapping:
            md_lines.append(f"| `{norm_lbl}` | `{label_mapping[norm_lbl]}` | Included | {cnt:,} |")
        else:
            md_lines.append(f"| `{norm_lbl}` | — | **Excluded** | {cnt:,} |")

    md_lines.extend(
        [
            "",
            "## 3. Class Distribution (Pre-Dedup, Post-Dedup, and Splits)",
            "",
            "| ID | Class | Pre-Dedup | Post-Dedup | Train | Val | Test | % of Post-Dedup |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    total_post = split_metadata["total_deduplicated_rows"]
    for cid, cls_name in enumerate(final_classes):
        pre = mapped_pre_dedup_counts[cls_name]
        post = post_dedup_dict[cls_name]
        tr = split_class_counts["train"][cls_name]
        va = split_class_counts["val"][cls_name]
        te = split_class_counts["test"][cls_name]
        pct = 100.0 * post / total_post if total_post else 0.0
        md_lines.append(f"| {cid} | `{cls_name}` | {pre:,} | {post:,} | {tr:,} | {va:,} | {te:,} | {pct:.3f}% |")

    md_lines.extend(
        [
            "",
            "## 4. Development Subsets (Derived Strictly From Final Splits)",
            "",
        ]
    )
    for name, sm in subsets_summary.items():
        md_lines.append(f"### `{name}` ({sm['actual_total_samples']:,} rows; train={sm['split_sizes']['train']:,}, val={sm['split_sizes']['val']:,}, test={sm['split_sizes']['test']:,})")
        md_lines.append("")
        md_lines.append("| Class | Total | Train | Val | Test |")
        md_lines.append("|---|---:|---:|---:|---:|")
        for cls_name in final_classes:
            md_lines.append(
                f"| `{cls_name}` | {sm['class_counts_total'][cls_name]:,} | "
                f"{sm['class_counts_by_split']['train'][cls_name]:,} | "
                f"{sm['class_counts_by_split']['val'][cls_name]:,} | "
                f"{sm['class_counts_by_split']['test'][cls_name]:,} |"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## 5. Feature-Specific Cleaning Rules",
            "",
            f"- **Duplicate column check**: `Fwd Header Length` vs `Fwd Header Length.1` checked on {dup_col_checked:,} rows; mismatches = **{dup_col_mismatches:,}** (`Fwd Header Length.1` dropped).",
            f"- **Dropped constant columns ({len(constant_cols_to_drop)})**: {', '.join(f'`{c}`' for c in sorted(constant_cols_to_drop))}",
            f"- **Destination Port**: `{'Dropped' if drop_dest_port else 'Kept'}` (toggleable via `preprocessing.drop_destination_port` in `config.yaml`).",
            f"- **Zero-variance features in train split**: {zero_var_train if zero_var_train else 'None'}",
            f"- **Sentinel `-1` preserved**: {', '.join(f'`{c}`' for c in sorted(sent_neg1_cols))}",
            f"- **Invalid negatives (`< 0`) replaced with `NaN` ({len(non_neg_cols)} rules)**: {', '.join(f'`{c}`' for c in sorted(non_neg_cols))}",
            "",
            "### Actual Cleaning Replacements Applied",
            "",
        ]
    )
    for stat_name, counter in cleaning_stats.items():
        if counter:
            md_lines.append(f"- **{stat_name}** (total={sum(counter.values()):,}):")
            for col, cnt in counter.most_common():
                md_lines.append(f"  - `{col}`: {cnt:,}")
        else:
            md_lines.append(f"- **{stat_name}**: 0")

    md_lines.extend(
        [
            "",
            "## 6. Memory & Disk Usage",
            "",
            f"- **Peak process RSS**: {peak_rss_mb:.2f} MiB",
            f"- **System total RAM**: {memory_report['system_total_ram_gb']:.2f} GiB",
            "",
            "| Artifact | Size (MiB) |",
            "|---|---:|",
        ]
    )
    for k, v in disk_usage.items():
        md_lines.append(f"| `{k}` | {v:.2f} |")

    (reports_dir / "preprocessing_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[Phase 2] Complete in {total_elapsed:.2f}s (peak RSS: {peak_rss_mb:.2f} MiB).")
    return {
        "feature_config": feature_config,
        "split_metadata": split_metadata,
        "memory_report": memory_report,
        "class_distribution": class_dist,
    }
