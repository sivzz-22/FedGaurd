"""Memory-efficient chunked inspection of raw CICIDS2017 CSV files.

Reads one file at a time in chunks to stay comfortably within 8 GB RAM.
Produces:
  - reports/dataset_inspection.json
  - reports/dataset_inspection_report.md
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
CHUNK_SIZE = 50_000


def detect_encoding(csv_path: Path) -> str:
    """Detect whether a file is valid UTF-8; otherwise fall back to cp1252/latin1."""
    raw_bytes = csv_path.read_bytes() if csv_path.stat().st_size < 10_000_000 else None
    if raw_bytes is not None:
        try:
            raw_bytes.decode("utf-8")
            return "utf-8"
        except UnicodeDecodeError:
            pass
    else:
        with csv_path.open("rb") as f:
            while True:
                buf = f.read(4 * 1024 * 1024)
                if not buf:
                    return "utf-8"
                try:
                    buf.decode("utf-8")
                except UnicodeDecodeError:
                    # Wait: check if split multibyte char at boundary; retry whole check via codecs
                    break
        import codecs

        decoder = codecs.getincrementaldecoder("utf-8")()
        with csv_path.open("rb") as f:
            while True:
                buf = f.read(4 * 1024 * 1024)
                if not buf:
                    decoder.decode(b"", final=True)
                    return "utf-8"
                try:
                    decoder.decode(buf, final=False)
                except UnicodeDecodeError:
                    break
    # Check cp1252 vs latin1
    import codecs

    decoder = codecs.getincrementaldecoder("cp1252")()
    try:
        with csv_path.open("rb") as f:
            while True:
                buf = f.read(4 * 1024 * 1024)
                if not buf:
                    decoder.decode(b"", final=True)
                    return "cp1252"
                decoder.decode(buf, final=False)
    except UnicodeDecodeError:
        return "latin1"


def find_label_column(columns: list[str]) -> str:
    for col in columns:
        if col.strip().lower() == "label":
            return col
    raise ValueError(f"No label column found in columns: {columns}")


def hash_chunk_rows(df: pd.DataFrame) -> np.ndarray:
    """Return structured 128-bit row hashes using two salted pandas hashes."""
    h1 = pd.util.hash_pandas_object(df, index=False, hash_key="0123456789abcdef").to_numpy(dtype=np.uint64)
    h2 = pd.util.hash_pandas_object(df, index=False, hash_key="fedcba9876543210").to_numpy(dtype=np.uint64)
    out = np.empty(len(df), dtype=[("h1", "<u8"), ("h2", "<u8")])
    out["h1"] = h1
    out["h2"] = h2
    return out


def inspect_all() -> dict[str, Any]:
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    per_file_stats: list[dict[str, Any]] = []
    global_label_counts: Counter[str] = Counter()
    global_label_counts_stripped: Counter[str] = Counter()
    global_nan_counts: Counter[str] = Counter()
    global_inf_pos_counts: Counter[str] = Counter()
    global_inf_neg_counts: Counter[str] = Counter()
    global_neg_counts: Counter[str] = Counter()
    global_non_numeric_samples: dict[str, set[str]] = {}
    global_dtypes: dict[str, set[str]] = {}
    global_min: dict[str, float] = {}
    global_max: dict[str, float] = {}
    global_n_finite: Counter[str] = Counter()
    global_nunique_track: dict[str, set[Any]] = {}  # capped at 5 values to detect constant/binary cols
    global_row_hashes: list[np.ndarray] = []
    global_row_count = 0
    reference_columns_raw: list[str] | None = None
    reference_columns_stripped: list[str] | None = None
    schema_mismatches: list[dict[str, Any]] = []

    for csv_path in csv_files:
        print(f"[INSPECTING] {csv_path.name} ({csv_path.stat().st_size / (1024*1024):.2f} MiB)...")
        encoding = detect_encoding(csv_path)

        file_rows = 0
        file_labels: Counter[str] = Counter()
        file_nans = 0
        file_infs = 0
        file_hashes: list[np.ndarray] = []
        file_columns_raw: list[str] | None = None
        file_columns_stripped: list[str] | None = None
        label_col_raw: str | None = None
        header_rows_inside_data = 0

        reader = pd.read_csv(
            csv_path,
            chunksize=CHUNK_SIZE,
            encoding=encoding,
            low_memory=False,
        )
        for chunk in reader:
            if file_columns_raw is None:
                file_columns_raw = list(chunk.columns)
                file_columns_stripped = [c.strip() for c in file_columns_raw]
                label_col_raw = find_label_column(file_columns_raw)
                if reference_columns_raw is None:
                    reference_columns_raw = file_columns_raw
                    reference_columns_stripped = file_columns_stripped
                elif file_columns_raw != reference_columns_raw:
                    schema_mismatches.append(
                        {
                            "file": csv_path.name,
                            "raw_columns_equal": False,
                            "stripped_columns_equal": file_columns_stripped == reference_columns_stripped,
                            "only_in_file": sorted(set(file_columns_stripped) - set(reference_columns_stripped or [])),
                            "missing_from_file": sorted(set(reference_columns_stripped or []) - set(file_columns_stripped)),
                        }
                    )

            # Check if any repeated header rows appear in data
            if label_col_raw is not None:
                lbl_series = chunk[label_col_raw]
                hdr_mask = lbl_series.astype(str).str.strip().str.lower() == "label"
                header_rows_inside_data += int(hdr_mask.sum())

                # Raw label counts (preserve exact strings including whitespace/NaN)
                for val, cnt in lbl_series.value_counts(dropna=False).items():
                    key = "<NaN>" if pd.isna(val) else str(val)
                    file_labels[key] += int(cnt)
                    global_label_counts[key] += int(cnt)
                    stripped_key = "<NaN>" if pd.isna(val) else str(val).strip()
                    global_label_counts_stripped[stripped_key] += int(cnt)

            # Strip column names consistently for global feature aggregation
            chunk.columns = [c.strip() for c in chunk.columns]
            file_rows += len(chunk)
            global_row_count += len(chunk)

            # Hash rows for duplicate detection (per-file and global)
            row_h = hash_chunk_rows(chunk)
            file_hashes.append(row_h)
            global_row_hashes.append(row_h)

            # Inspect each feature column
            for col in chunk.columns:
                series = chunk[col]
                global_dtypes.setdefault(col, set()).add(str(series.dtype))

                nan_cnt = int(series.isna().sum())
                if nan_cnt:
                    global_nan_counts[col] += nan_cnt
                    file_nans += nan_cnt

                if col == "Label":
                    continue

                if pd.api.types.is_numeric_dtype(series):
                    arr = series.to_numpy(dtype=np.float64, copy=False)
                else:
                    # Attempt numeric coercion to detect polluted string values
                    coerced = pd.to_numeric(series, errors="coerce")
                    bad_mask = coerced.isna() & series.notna()
                    if bad_mask.any():
                        samples = series[bad_mask].astype(str).unique()[:5]
                        s_set = global_non_numeric_samples.setdefault(col, set())
                        for s in samples:
                            if len(s_set) < 10:
                                s_set.add(s)
                    arr = coerced.to_numpy(dtype=np.float64, copy=False)

                pos_inf = int(np.isposinf(arr).sum())
                neg_inf = int(np.isneginf(arr).sum())
                if pos_inf:
                    global_inf_pos_counts[col] += pos_inf
                    file_infs += pos_inf
                if neg_inf:
                    global_inf_neg_counts[col] += neg_inf
                    file_infs += neg_inf

                finite_mask = np.isfinite(arr)
                n_fin = int(finite_mask.sum())
                if n_fin > 0:
                    fin_vals = arr[finite_mask]
                    global_n_finite[col] += n_fin
                    neg_cnt = int((fin_vals < 0).sum())
                    if neg_cnt:
                        global_neg_counts[col] += neg_cnt

                    cmin = float(fin_vals.min())
                    cmax = float(fin_vals.max())
                    if col not in global_min or cmin < global_min[col]:
                        global_min[col] = cmin
                    if col not in global_max or cmax > global_max[col]:
                        global_max[col] = cmax

                    tracked = global_nunique_track.setdefault(col, set())
                    if len(tracked) < 5:
                        for v in np.unique(fin_vals)[:5]:
                            tracked.add(float(v))
                            if len(tracked) >= 5:
                                break

        # File-level duplicate count
        if file_hashes:
            all_fh = np.concatenate(file_hashes)
            unique_fh = np.unique(all_fh)
            file_dups = int(len(all_fh) - len(unique_fh))
        else:
            file_dups = 0

        # Check duplicate column names (e.g. CICIDS2017 often has 'Fwd Header Length' twice!)
        col_name_counts = Counter(file_columns_stripped or [])
        duplicate_col_names = {k: v for k, v in col_name_counts.items() if v > 1}

        per_file_stats.append(
            {
                "filename": csv_path.name,
                "size_bytes": csv_path.stat().st_size,
                "size_mib": round(csv_path.stat().st_size / (1024 * 1024), 2),
                "encoding": encoding,
                "num_rows": file_rows,
                "num_columns": len(file_columns_raw or []),
                "label_column_raw": label_col_raw,
                "duplicate_column_names": duplicate_col_names,
                "embedded_header_rows": header_rows_inside_data,
                "total_nans": file_nans,
                "total_infs": file_infs,
                "within_file_exact_duplicates": file_dups,
                "labels": dict(file_labels.most_common()),
            }
        )
        print(
            f"  -> rows={file_rows:,}, cols={len(file_columns_raw or [])}, enc={encoding}, "
            f"nans={file_nans:,}, infs={file_infs:,}, file_dups={file_dups:,}, classes={len(file_labels)}"
        )

    # Note on duplicate column names inside pandas: pandas renames duplicate 'Fwd Header Length' to 'Fwd Header Length.1'
    # Let's explicitly check raw first line header of first CSV file!
    first_header_raw = csv_files[0].open("r", encoding=per_file_stats[0]["encoding"]).readline().rstrip("\r\n").split(",")
    first_header_stripped = [c.strip() for c in first_header_raw]
    raw_dup_cols = {k: v for k, v in Counter(first_header_stripped).items() if v > 1}

    # Global exact duplicates across merged dataset
    all_gh = np.concatenate(global_row_hashes)
    unique_gh = np.unique(all_gh)
    global_dups = int(len(all_gh) - len(unique_gh))
    del all_gh, unique_gh, global_row_hashes

    # Identify constant features (<= 1 unique finite value)
    constant_columns = sorted(
        col
        for col in (reference_columns_stripped or [])
        if col != "Label"
        and (
            global_n_finite[col] == 0
            or (col in global_min and col in global_max and math.isclose(global_min[col], global_max[col], rel_tol=0.0, abs_tol=0.0))
        )
    )

    # Identify identifier / leakage candidate columns
    id_keywords = ("flow id", "ip", "port", "timestamp", "time")
    suspicious_cols = [
        col
        for col in (reference_columns_stripped or [])
        if col != "Label" and any(kw in col.lower() for kw in id_keywords)
    ]

    # Columns with leading/trailing whitespace in raw CSV header
    whitespace_columns = [c for c in first_header_raw if c != c.strip()]

    # Non-ASCII label inspection
    non_ascii_labels = [
        {"label": k, "repr": repr(k), "count": v}
        for k, v in global_label_counts.items()
        if any(ord(ch) > 127 for ch in k)
    ]

    report: dict[str, Any] = {
        "summary": {
            "num_files": len(per_file_stats),
            "total_size_mib": round(sum(f["size_bytes"] for f in per_file_stats) / (1024 * 1024), 2),
            "total_rows": global_row_count,
            "num_columns_per_file": len(first_header_raw),
            "global_exact_duplicates": global_dups,
            "global_unique_rows": global_row_count - global_dups,
            "duplicate_rate_pct": round(100.0 * global_dups / global_row_count, 3) if global_row_count else 0.0,
            "total_nans": sum(global_nan_counts.values()),
            "total_pos_infs": sum(global_inf_pos_counts.values()),
            "total_neg_infs": sum(global_inf_neg_counts.values()),
            "num_raw_labels": len(global_label_counts),
            "num_constant_columns": len(constant_columns),
            "raw_duplicate_column_names": raw_dup_cols,
            "whitespace_column_count": len(whitespace_columns),
            "schema_mismatches": schema_mismatches,
        },
        "raw_columns_first_file": first_header_raw,
        "stripped_columns_first_file": first_header_stripped,
        "whitespace_columns": whitespace_columns,
        "pandas_deduped_columns": reference_columns_stripped,
        "global_labels_raw": dict(global_label_counts.most_common()),
        "global_labels_stripped": dict(global_label_counts_stripped.most_common()),
        "non_ascii_labels": non_ascii_labels,
        "nan_counts_by_column": dict(global_nan_counts.most_common()),
        "pos_inf_counts_by_column": dict(global_inf_pos_counts.most_common()),
        "neg_inf_counts_by_column": dict(global_inf_neg_counts.most_common()),
        "negative_value_counts_by_column": dict(global_neg_counts.most_common()),
        "non_numeric_samples_by_column": {k: sorted(v) for k, v in global_non_numeric_samples.items()},
        "dtypes_by_column": {k: sorted(v) for k, v in global_dtypes.items()},
        "constant_columns": constant_columns,
        "suspicious_identifier_or_time_columns": suspicious_cols,
        "per_file": per_file_stats,
    }

    json_path = REPORTS_DIR / "dataset_inspection.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# FedGuard — Phase 1 Dataset Inspection Report",
        "",
        "Source: `c01dsnap/CIC-IDS2017` (Hugging Face)",
        "",
        "## 1. Overall Summary",
        "",
        f"- **Files inspected**: {report['summary']['num_files']}",
        f"- **Total raw CSV size**: {report['summary']['total_size_mib']:.2f} MiB",
        f"- **Total rows**: {report['summary']['total_rows']:,}",
        f"- **Columns per file**: {report['summary']['num_columns_per_file']}",
        f"- **Columns with leading/trailing whitespace**: {report['summary']['whitespace_column_count']}",
        f"- **Raw duplicate column names**: `{report['summary']['raw_duplicate_column_names']}`",
        f"- **Schema mismatches across files**: {len(schema_mismatches)}",
        f"- **Global exact duplicate rows (128-bit hash)**: {global_dups:,} ({report['summary']['duplicate_rate_pct']:.3f}%)",
        f"- **Global unique rows**: {report['summary']['global_unique_rows']:,}",
        f"- **Total NaN cells**: {report['summary']['total_nans']:,}",
        f"- **Total +Inf cells**: {report['summary']['total_pos_infs']:,}",
        f"- **Total -Inf cells**: {report['summary']['total_neg_infs']:,}",
        f"- **Unique raw label strings**: {report['summary']['num_raw_labels']}",
        f"- **Constant features (min == max)**: {len(constant_columns)}",
        "",
        "## 2. Per-File Breakdown",
        "",
        "| File | Size (MiB) | Encoding | Rows | Cols | NaNs | Infs | Within-File Dups | Classes |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in per_file_stats:
        md_lines.append(
            f"| `{f['filename']}` | {f['size_mib']:.2f} | {f['encoding']} | {f['num_rows']:,} | "
            f"{f['num_columns']} | {f['total_nans']:,} | {f['total_infs']:,} | "
            f"{f['within_file_exact_duplicates']:,} | {len(f['labels'])} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Raw Class Distribution (Combined)",
            "",
            "| Raw Label | Count | % of Total | Contains Non-ASCII |",
            "|---|---:|---:|---|",
        ]
    )
    for lbl, cnt in global_label_counts.most_common():
        pct = 100.0 * cnt / global_row_count if global_row_count else 0.0
        non_ascii = "Yes" if any(ord(ch) > 127 for ch in lbl) else "No"
        md_lines.append(f"| `{lbl}` | {cnt:,} | {pct:.4f}% | {non_ascii} |")

    if non_ascii_labels:
        md_lines.extend(["", "### Non-ASCII Label Representations", ""])
        for item in non_ascii_labels:
            md_lines.append(f"- `{item['repr']}` (count: {item['count']:,})")

    md_lines.extend(
        [
            "",
            "## 4. Data Quality Findings",
            "",
            f"### 4.1 Columns with NaN Values ({len(global_nan_counts)})",
            "",
        ]
    )
    if global_nan_counts:
        for col, cnt in global_nan_counts.most_common():
            md_lines.append(f"- `{col}`: {cnt:,}")
    else:
        md_lines.append("- None")

    md_lines.extend(["", f"### 4.2 Columns with +Inf Values ({len(global_inf_pos_counts)})", ""])
    if global_inf_pos_counts:
        for col, cnt in global_inf_pos_counts.most_common():
            md_lines.append(f"- `{col}`: {cnt:,}")
    else:
        md_lines.append("- None")

    md_lines.extend(["", f"### 4.3 Columns with -Inf Values ({len(global_inf_neg_counts)})", ""])
    if global_inf_neg_counts:
        for col, cnt in global_inf_neg_counts.most_common():
            md_lines.append(f"- `{col}`: {cnt:,}")
    else:
        md_lines.append("- None")

    md_lines.extend(["", f"### 4.4 Constant Features ({len(constant_columns)})", ""])
    if constant_columns:
        for col in constant_columns:
            md_lines.append(f"- `{col}` (value: {global_min.get(col)})")
    else:
        md_lines.append("- None")

    md_lines.extend(["", f"### 4.5 Non-Numeric / Unparseable Feature Values ({len(global_non_numeric_samples)})", ""])
    if global_non_numeric_samples:
        for col, samples in global_non_numeric_samples.items():
            md_lines.append(f"- `{col}`: {samples}")
    else:
        md_lines.append("- None (all non-Label columns parsed as numeric).")

    md_lines.extend(["", f"### 4.6 Identifier / Port / Time Candidate Columns ({len(suspicious_cols)})", ""])
    for col in suspicious_cols:
        md_lines.append(f"- `{col}`")

    md_lines.extend(["", f"### 4.7 Columns with Negative Values (Top 20)", ""])
    for col, cnt in global_neg_counts.most_common(20):
        md_lines.append(f"- `{col}`: {cnt:,} negative values (min: {global_min.get(col)})")

    md_path = REPORTS_DIR / "dataset_inspection_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved inspection JSON: {json_path}")
    print(f"Saved inspection report: {md_path}")
    return report


if __name__ == "__main__":
    inspect_all()
