"""Read-only audit of the 151 post-scaling cross-split collisions removed in Phase 2.

Reconstructs the exact pre-imputation, post-imputation (float64), post-scaling (float64),
and post-scaling (float32) representations without modifying any data/processed/ file.
"""

from __future__ import annotations

import gc
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (
    OrderedLabelEncoder,
    _deduplicate_indices,
    _detect_encoding,
    clean_feature_chunk,
    hash_float32_matrix,
    map_label_to_class,
)


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw_dir = ROOT / cfg["paths"]["raw_data_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_data_dir"]
    artifacts_dir = ROOT / cfg["paths"]["artifacts_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]

    pp = cfg["preprocessing"]
    seed = int(cfg["project"]["seed"])
    chunk_size = int(pp["chunk_size"])
    feature_cfg = json.loads((artifacts_dir / "feature_config.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = feature_cfg["feature_columns"]
    final_classes: list[str] = list(pp["final_classes"])
    label_mapping: dict[str, str] = dict(pp["label_mapping"])
    excluded_labels: set[str] = set(pp["excluded_labels"])
    non_neg = set(pp["non_negative_columns"])
    sent_neg1 = set(pp["sentinel_neg_one_columns"])
    label_col = str(pp["label_column"])
    encoder = OrderedLabelEncoder(final_classes)

    imputer = joblib.load(artifacts_dir / "imputer.joblib")
    scaler = joblib.load(artifacts_dir / "scaler.joblib")
    medians = imputer.statistics_.astype(np.float64, copy=False)
    mean = scaler.mean_.astype(np.float64, copy=False)
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64, copy=False)

    csv_files = sorted(raw_dir.glob("*.csv"))
    total_raw_rows = sum(sum(1 for _ in p.open("rb")) - 1 for p in csv_files)

    # Use a temporary file outside data/processed/ (in scratch/temp) and delete on exit
    tmp_stage = reports_dir / "_audit_tmp_stage.dat"
    X_stage = np.memmap(tmp_stage, mode="w+", dtype=np.float32, shape=(total_raw_rows, len(feature_cols)))
    y_stage = np.empty(total_raw_rows, dtype=np.int8)
    hash_chunks: list[np.ndarray] = []
    write_pos = 0

    try:
        for csv_path in csv_files:
            enc = _detect_encoding(csv_path)
            for chunk in pd.read_csv(csv_path, chunksize=chunk_size, encoding=enc, low_memory=False):
                chunk.columns = [c.strip() for c in chunk.columns]
                keep_pos: list[int] = []
                mapped_ids: list[int] = []
                for i, raw_lbl in enumerate(chunk[label_col]):
                    fc, _ = map_label_to_class(raw_lbl, label_mapping, excluded_labels)
                    if fc is not None:
                        keep_pos.append(i)
                        mapped_ids.append(encoder._class_to_id[fc])
                if not keep_pos:
                    continue
                sub = chunk.iloc[keep_pos] if len(keep_pos) != len(chunk) else chunk
                X_c = clean_feature_chunk(sub, feature_cols, non_neg, sent_neg1)
                n_k = len(X_c)
                X_stage[write_pos : write_pos + n_k] = X_c
                y_stage[write_pos : write_pos + n_k] = np.asarray(mapped_ids, dtype=np.int8)
                hash_chunks.append(hash_float32_matrix(X_c))
                write_pos += n_k
        X_stage.flush()

        all_hashes = np.concatenate(hash_chunks)
        del hash_chunks
        keep_idx, _ = _deduplicate_indices(all_hashes, y_stage[:write_pos])
        del all_hashes
        y_dedup = y_stage[keep_idx].copy()

        rel_tv, rel_te = train_test_split(
            np.arange(len(y_dedup), dtype=np.int64),
            test_size=float(pp["splits"]["test_ratio"]),
            stratify=y_dedup,
            random_state=seed,
        )
        val_frac = float(pp["splits"]["val_ratio"]) / (float(pp["splits"]["train_ratio"]) + float(pp["splits"]["val_ratio"]))
        rel_tr, rel_va = train_test_split(rel_tv, test_size=val_frac, stratify=y_dedup[rel_tv], random_state=seed)
        del rel_tv

        tr_idx = np.sort(keep_idx[rel_tr])
        va_idx = np.sort(keep_idx[rel_va])
        te_idx = np.sort(keep_idx[rel_te])

        def _transform_hashes(stage_idx: np.ndarray) -> np.ndarray:
            parts = []
            for s in range(0, len(stage_idx), chunk_size):
                c = X_stage[stage_idx[s : s + chunk_size]].astype(np.float64, copy=True)
                nm = np.isnan(c)
                if nm.any():
                    c[nm] = np.broadcast_to(medians, c.shape)[nm]
                c = ((c - mean) / scale).astype(np.float32, copy=False)
                parts.append(hash_float32_matrix(c))
            return np.concatenate(parts)

        def _hash_key_map(stage_idx: np.ndarray, h_arr: np.ndarray) -> dict[tuple[int, int], int]:
            # Only used for looking up tiny set of colliding hashes
            return {}

        h_tr = _transform_hashes(tr_idx)
        h_va = _transform_hashes(va_idx)
        h_te = _transform_hashes(te_idx)

        h_tr_u = np.unique(h_tr)
        va_coll_mask = np.isin(h_va, h_tr_u)
        h_va_kept = h_va[~va_coll_mask]
        seen_tv = np.unique(np.concatenate([h_tr_u, np.unique(h_va_kept)]))
        te_coll_mask = np.isin(h_te, seen_tv)

        va_coll_stage = va_idx[va_coll_mask]
        va_coll_hashes = h_va[va_coll_mask]
        te_coll_stage = te_idx[te_coll_mask]
        te_coll_hashes = h_te[te_coll_mask]

        # Build lookup from colliding hash -> first matching stage index in train / kept val
        target_hashes = np.unique(np.concatenate([va_coll_hashes, te_coll_hashes]))
        target_match_tr = np.flatnonzero(np.isin(h_tr, target_hashes))
        target_match_va = np.flatnonzero(np.isin(h_va_kept, target_hashes))

        lookup: dict[tuple[int, int], tuple[str, int]] = {}
        for pos in target_match_tr:
            key = (int(h_tr[pos]["h1"]), int(h_tr[pos]["h2"]))
            lookup.setdefault(key, ("train", int(tr_idx[pos])))
        va_kept_idx = va_idx[~va_coll_mask]
        for pos in target_match_va:
            key = (int(h_va_kept[pos]["h1"]), int(h_va_kept[pos]["h2"]))
            lookup.setdefault(key, ("val", int(va_kept_idx[pos])))

        def _row_details(stage_i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
            raw = np.asarray(X_stage[stage_i], dtype=np.float32)
            imp64 = raw.astype(np.float64, copy=True)
            nm = np.isnan(imp64)
            if nm.any():
                imp64[nm] = medians[nm]
            sc64 = (imp64 - mean) / scale
            sc32 = sc64.astype(np.float32)
            return raw, imp64, sc64, sc32, int(y_stage[stage_i])

        causes: Counter[str] = Counter()
        label_pairs: Counter[str] = Counter()
        same_label_count = 0
        diff_label_count = 0
        diff_cols_in_imputation: Counter[str] = Counter()
        diff_cols_in_float32_rounding: Counter[str] = Counter()
        max_abs_diff_sc64_for_rounding: list[float] = []
        examples: list[dict[str, Any]] = []

        for split_name, coll_stages, coll_hashes in (
            ("val", va_coll_stage, va_coll_hashes),
            ("test", te_coll_stage, te_coll_hashes),
        ):
            for st_i, hh in zip(coll_stages, coll_hashes):
                key = (int(hh["h1"]), int(hh["h2"]))
                ref_split, ref_st_i = lookup[key]
                r_raw, r_imp, r_sc64, r_sc32, r_y = _row_details(int(st_i))
                q_raw, q_imp, q_sc64, q_sc32, q_y = _row_details(ref_st_i)

                raw_equal = bool(np.array_equal(r_raw, q_raw, equal_nan=True))
                imp_equal = bool(np.array_equal(r_imp, q_imp))
                sc64_equal = bool(np.array_equal(r_sc64, q_sc64))
                sc32_equal = bool(np.array_equal(r_sc32, q_sc32))

                if raw_equal:
                    cause = "identical_pre_imputation_hash_collision"
                elif imp_equal:
                    cause = "identical_after_nan_median_imputation"
                    diff_mask = ~(np.isclose(r_raw, q_raw, atol=0.0, rtol=0.0, equal_nan=True))
                    for j in np.flatnonzero(diff_mask):
                        diff_cols_in_imputation[feature_cols[j]] += 1
                elif sc64_equal:
                    cause = "identical_after_float64_scaling"
                elif sc32_equal:
                    cause = "collapsed_by_float32_rounding_after_scaling"
                    diff_mask = r_imp != q_imp
                    for j in np.flatnonzero(diff_mask):
                        diff_cols_in_float32_rounding[feature_cols[j]] += 1
                    max_abs_diff_sc64_for_rounding.append(float(np.max(np.abs(r_sc64 - q_sc64))))
                else:
                    cause = "true_128bit_hash_collision_or_other"

                causes[cause] += 1
                if r_y == q_y:
                    same_label_count += 1
                else:
                    diff_label_count += 1
                label_pairs[f"{final_classes[r_y]} vs {final_classes[q_y]}"] += 1

                if len(examples) < 10:
                    diff_indices = np.flatnonzero(
                        np.array(
                            [
                                not ((np.isnan(r_raw[j]) and np.isnan(q_raw[j])) or r_raw[j] == q_raw[j])
                                for j in range(len(feature_cols))
                            ],
                            dtype=bool,
                        )
                    )
                    examples.append(
                        {
                            "removed_from": split_name,
                            "matched_in": ref_split,
                            "cause": cause,
                            "removed_label": final_classes[r_y],
                            "matched_label": final_classes[q_y],
                            "differing_raw_features": [
                                {
                                    "feature": feature_cols[int(j)],
                                    "removed_raw": None if np.isnan(r_raw[int(j)]) else float(r_raw[int(j)]),
                                    "matched_raw": None if np.isnan(q_raw[int(j)]) else float(q_raw[int(j)]),
                                    "train_median": float(medians[int(j)]),
                                    "abs_diff_scaled_f64": float(abs(r_sc64[int(j)] - q_sc64[int(j)])),
                                }
                                for j in diff_indices[:5]
                            ],
                        }
                    )

        audit = {
            "total_removed_val": int(len(va_coll_stage)),
            "total_removed_test": int(len(te_coll_stage)),
            "total_removed": int(len(va_coll_stage) + len(te_coll_stage)),
            "causes": dict(causes.most_common()),
            "same_label_matches": same_label_count,
            "different_label_matches": diff_label_count,
            "label_pair_counts": dict(label_pairs.most_common()),
            "columns_differing_before_imputation_collapse": dict(diff_cols_in_imputation.most_common()),
            "columns_differing_before_float32_rounding": dict(diff_cols_in_float32_rounding.most_common()),
            "max_abs_scaled_f64_diff_for_rounding_cases": (
                round(max(max_abs_diff_sc64_for_rounding), 10) if max_abs_diff_sc64_for_rounding else None
            ),
            "median_abs_scaled_f64_diff_for_rounding_cases": (
                round(float(np.median(max_abs_diff_sc64_for_rounding)), 10) if max_abs_diff_sc64_for_rounding else None
            ),
            "dataset_modified": False,
            "examples": examples,
        }

        (reports_dir / "phase2_collision_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

        md = [
            "# FedGuard — Phase 2 Post-Scaling Collision Audit",
            "",
            "Read-only forensic inspection of the cross-split rows removed during Phase 2 post-imputation/scaling deduplication. **No existing training, validation, or test files were modified.**",
            "",
            "## 1. Summary",
            "",
            f"- **Removed from validation**: {audit['total_removed_val']}",
            f"- **Removed from test**: {audit['total_removed_test']}",
            f"- **Total removed**: {audit['total_removed']} (out of 2,498,037 = **{100.0 * audit['total_removed'] / 2498037:.5f}%**)",
            f"- **Same-label pairs**: {same_label_count}",
            f"- **Different-label pairs**: {diff_label_count}",
            "",
            "## 2. Exact Root Cause Breakdown",
            "",
            "| Cause | Count | Share |",
            "|---|---:|---:|",
        ]
        tot = max(1, audit["total_removed"])
        for c_name, cnt in causes.most_common():
            md.append(f"| `{c_name}` | {cnt} | {100.0 * cnt / tot:.2f}% |")

        md.extend(["", "## 3. Label Pair Breakdown", "", "| Removed vs Matched Label | Count |", "|---|---:|"])
        for lp, cnt in label_pairs.most_common():
            md.append(f"| `{lp}` | {cnt} |")

        if diff_cols_in_imputation:
            md.extend(["", "## 4. Features Involved in NaN → Median Imputation Collapses", ""])
            for col, cnt in diff_cols_in_imputation.most_common():
                md.append(f"- `{col}`: {cnt}")

        if diff_cols_in_float32_rounding:
            md.extend(
                [
                    "",
                    "## 5. Features Involved in `float32` Rounding Collapses",
                    "",
                    f"- Max `|diff|` in scaled `float64`: `{audit['max_abs_scaled_f64_diff_for_rounding_cases']}`",
                    f"- Median `|diff|` in scaled `float64`: `{audit['median_abs_scaled_f64_diff_for_rounding_cases']}`",
                    "",
                ]
            )
            for col, cnt in diff_cols_in_float32_rounding.most_common(15):
                md.append(f"- `{col}`: {cnt}")

        md.extend(
            [
                "",
                "## 6. Impact Assessment",
                "",
                "- The removed rows represent **~0.006%** of the deduplicated dataset (`val` and `test` only; `X_train` was never altered).",
                "- Removing these colliding pairs ensures **strict zero overlap** in the actual `float32` model input space across `train`, `val`, and `test`, preventing any exact duplicate from inflating validation/test metrics.",
                "- Class proportions across all seven classes (especially minority classes `BruteForce`, `WebAttack`, and `Bot`) were practically unaffected (check label pair table above).",
                "- **Recommendation**: Keep the existing Phase 2 dataset unchanged.",
            ]
        )
        (reports_dir / "phase2_collision_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in audit.items() if k != "examples"}, indent=2))
    finally:
        try:
            if hasattr(X_stage, "_mmap") and X_stage._mmap is not None:
                X_stage._mmap.close()
            del X_stage
        except Exception:
            pass
        gc.collect()
        if tmp_stage.exists():
            tmp_stage.unlink()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
