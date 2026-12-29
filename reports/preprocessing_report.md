# FedGuard — Phase 2 Preprocessing Report

## 1. Pipeline Summary

- **Raw CSV rows read**: 2,830,743
- **Excluded ultra-rare class rows**: 68
- **Rows after class filtering**: 2,830,675
- **Unique cleaned feature vectors**: 2,498,756
- **Same-label exact duplicates dropped**: 325,494
- **Conflicting-label feature groups dropped**: 719 groups (7,144 rows)
- **Post-imputation/scaling cross-split collisions removed**: val=64, test=87
- **Final deduplicated rows**: 2,497,886
- **Final feature count**: 69 (`Destination Port` kept: True)
- **Train / Val / Test sizes**: 1,748,625 / 374,642 / 374,619
- **Runtime**: 70.35 s
- **Peak process RSS**: 991.62 MiB

## 2. Final Class Mapping & Exclusions

| Raw Label (Normalized) | Mapped Class | Status | Count |
|---|---|---|---:|
| `BENIGN` | `BENIGN` | Included | 2,273,097 |
| `DoS Hulk` | `DoS` | Included | 231,073 |
| `PortScan` | `PortScan` | Included | 158,930 |
| `DDoS` | `DDoS` | Included | 128,027 |
| `DoS GoldenEye` | `DoS` | Included | 10,293 |
| `FTP-Patator` | `BruteForce` | Included | 7,938 |
| `SSH-Patator` | `BruteForce` | Included | 5,897 |
| `DoS slowloris` | `DoS` | Included | 5,796 |
| `DoS Slowhttptest` | `DoS` | Included | 5,499 |
| `Bot` | `Bot` | Included | 1,966 |
| `Web Attack Brute Force` | `WebAttack` | Included | 1,507 |
| `Web Attack XSS` | `WebAttack` | Included | 652 |
| `Infiltration` | — | **Excluded** | 36 |
| `Web Attack Sql Injection` | — | **Excluded** | 21 |
| `Heartbleed` | — | **Excluded** | 11 |

## 3. Class Distribution (Pre-Dedup, Post-Dedup, and Splits)

| ID | Class | Pre-Dedup | Post-Dedup | Train | Val | Test | % of Post-Dedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `BENIGN` | 2,273,097 | 2,072,842 | 1,451,071 | 310,889 | 310,882 | 82.984% |
| 1 | `DDoS` | 128,027 | 128,013 | 89,609 | 19,202 | 19,202 | 5.125% |
| 2 | `DoS` | 252,661 | 193,549 | 135,507 | 29,029 | 29,013 | 7.749% |
| 3 | `PortScan` | 158,930 | 90,255 | 63,179 | 13,538 | 13,538 | 3.613% |
| 4 | `BruteForce` | 13,835 | 9,152 | 6,406 | 1,373 | 1,373 | 0.366% |
| 5 | `WebAttack` | 2,159 | 2,122 | 1,486 | 318 | 318 | 0.085% |
| 6 | `Bot` | 1,966 | 1,953 | 1,367 | 293 | 293 | 0.078% |

## 4. Development Subsets (Derived Strictly From Final Splits)

### `dev_100k` (99,999 rows; train=69,999, val=15,000, test=15,000)

| Class | Total | Train | Val | Test |
|---|---:|---:|---:|---:|
| `BENIGN` | 80,860 | 56,602 | 12,129 | 12,129 |
| `DDoS` | 5,019 | 3,513 | 753 | 753 |
| `DoS` | 7,574 | 5,302 | 1,136 | 1,136 |
| `PortScan` | 3,546 | 2,482 | 532 | 532 |
| `BruteForce` | 1,000 | 700 | 150 | 150 |
| `WebAttack` | 1,000 | 700 | 150 | 150 |
| `Bot` | 1,000 | 700 | 150 | 150 |

### `dev_300k` (300,001 rows; train=210,001, val=45,000, test=45,000)

| Class | Total | Train | Val | Test |
|---|---:|---:|---:|---:|
| `BENIGN` | 245,239 | 171,667 | 36,786 | 36,786 |
| `DDoS` | 15,174 | 10,622 | 2,276 | 2,276 |
| `DoS` | 22,927 | 16,049 | 3,439 | 3,439 |
| `PortScan` | 10,708 | 7,496 | 1,606 | 1,606 |
| `BruteForce` | 2,000 | 1,400 | 300 | 300 |
| `WebAttack` | 2,000 | 1,400 | 300 | 300 |
| `Bot` | 1,953 | 1,367 | 293 | 293 |

## 5. Feature-Specific Cleaning Rules

- **Duplicate column check**: `Fwd Header Length` vs `Fwd Header Length.1` checked on 2,830,743 rows; mismatches = **0** (`Fwd Header Length.1` dropped).
- **Dropped constant columns (8)**: `Bwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bulk Rate`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`
- **Destination Port**: `Kept` (toggleable via `preprocessing.drop_destination_port` in `config.yaml`).
- **Zero-variance features in train split**: None
- **Sentinel `-1` preserved**: `Init_Win_bytes_backward`, `Init_Win_bytes_forward`
- **Invalid negatives (`< 0`) replaced with `NaN` (22 rules)**: `Bwd Header Length`, `Bwd IAT Max`, `Bwd IAT Mean`, `Bwd IAT Min`, `Bwd IAT Std`, `Bwd IAT Total`, `Bwd Packets/s`, `Flow Bytes/s`, `Flow Duration`, `Flow IAT Max`, `Flow IAT Mean`, `Flow IAT Min`, `Flow IAT Std`, `Flow Packets/s`, `Fwd Header Length`, `Fwd IAT Max`, `Fwd IAT Mean`, `Fwd IAT Min`, `Fwd IAT Std`, `Fwd IAT Total`, `Fwd Packets/s`, `min_seg_size_forward`

### Actual Cleaning Replacements Applied

- **raw_nan_replaced** (total=1,358):
  - `Flow Bytes/s`: 1,358
- **pos_inf_replaced** (total=4,376):
  - `Flow Packets/s`: 2,867
  - `Flow Bytes/s`: 1,509
- **neg_inf_replaced**: 0
- **invalid_negative_to_nan** (total=3,540):
  - `Flow IAT Min`: 2,886
  - `Flow Duration`: 115
  - `Flow Packets/s`: 115
  - `Flow IAT Mean`: 115
  - `Flow IAT Max`: 115
  - `Flow Bytes/s`: 85
  - `Fwd Header Length`: 35
  - `min_seg_size_forward`: 35
  - `Bwd Header Length`: 22
  - `Fwd IAT Min`: 17
- **sentinel_neg_one_preserved** (total=2,442,738):
  - `Init_Win_bytes_backward`: 1,441,549
  - `Init_Win_bytes_forward`: 1,001,189
- **invalid_lt_neg_one_to_nan**: 0
- **float32_overflow_to_nan**: 0

## 6. Memory & Disk Usage

- **Peak process RSS**: 991.62 MiB
- **System total RAM**: 7.34 GiB

| Artifact | Size (MiB) |
|---|---:|
| `X_train.npy_mb` | 460.26 |
| `X_val.npy_mb` | 98.61 |
| `X_test.npy_mb` | 98.61 |
| `y_train.npy_mb` | 1.67 |
| `y_val.npy_mb` | 0.36 |
| `y_test.npy_mb` | 0.36 |
| `subset_dev_100k_total_mb` | 26.74 |
| `subset_dev_300k_total_mb` | 80.23 |
