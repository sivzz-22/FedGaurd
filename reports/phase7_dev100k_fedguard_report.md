# FedGuard — Phase 7 Class-Aware Federated Aggregation Report (`dev_100k`, α=`0.5`)

> **Fairness Parity**: Exact same CNN architecture, seed (`42`), initial global hash, optimizer (`AdamW`), learning rate (`0.001`), batch size (`32`), local epochs (`1`), communication rounds (`5`), and Phase 3 partitions as Phase 6 FedAvg. Test set evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.

## 1. Run Summary & Integrity

- **Dataset source**: `dev_100k` | **Alpha**: `0.5` | **Clients**: `5`
- **Rounds**: `5` | **Local epochs**: `1` | **Batch size**: `32`
- **Initial global SHA-256**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **Exact init hash match with Phase 6 FedAvg**: `True`
- **Best validation round**: `R5`
- **All rounds client init == global hash**: `True`
- **All rounds global weights changed**: `True`
- **All rounds client/global states unmutated**: `True`
- **All shared & class-aware weights valid**: `True`
- **Best / Final checkpoints**: `models/phase7/dev_100k_alpha_0.5/best_global.pt` / `models/phase7/dev_100k_alpha_0.5/final_global.pt`

## 2. Round-by-Round Global Validation Comparison

| Round | FedGuard Loss | FedGuard Acc | FedGuard Macro-F1 | FedGuard W-F1 | FedAvg Macro-F1 | Δ Macro-F1 (FG − FA) |
|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0.3487 | 0.8719 | 0.2411 | 0.8193 | 0.2401 | +0.0011 |
| R2 | 0.1469 | 0.9469 | 0.7387 | 0.9420 | 0.6797 | +0.0590 |
| R3 | 0.1150 | 0.9577 | 0.7748 | 0.9541 | 0.7440 | +0.0308 |
| R4 | 0.0999 | 0.9605 | 0.8355 | 0.9596 | 0.7415 | +0.0940 |
| R5 | 0.0892 | 0.9650 | 0.8738 | 0.9654 | 0.8644 | +0.0094 |

## 3. Global Test Comparison (Best Validation Checkpoints)

| Method | Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Centralized CNN (Phase 4) | `dev_100k` test | 0.0650 | 0.9749 | 0.9187 | 0.9201 | 0.9116 | 0.9750 |
| FedAvg (Phase 6, R5) | `dev_100k` test | 0.0982 | 0.9637 | 0.9017 | 0.8529 | 0.8670 | 0.9627 |
| **FedGuard (Phase 7, R5)** | `dev_100k` test | 0.0899 | 0.9645 | 0.8701 | 0.8918 | 0.8730 | 0.9651 |

- **Measured Δ Macro-F1 (FedGuard − FedAvg, global test)**: **`+0.0060`**
- **Measured Δ Accuracy (FedGuard − FedAvg, global test)**: **`+0.0008`**
- **Measured Δ Weighted-F1 (FedGuard − FedAvg, global test)**: **`+0.0024`**

## 4. Per-Class Global Test Metrics (FedGuard vs FedAvg)

| Class | Support | FG Prec | FG Rec | FG F1 | FA Rec | FA F1 | Δ Recall (FG−FA) | Δ F1 (FG−FA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BENIGN` | 12,129 | 0.9806 | 0.9767 | 0.9786 | 0.9888 | 0.9798 | -0.0121 | -0.0012 |
| `DDoS` | 753 | 0.9972 | 0.9588 | 0.9777 | 0.9084 | 0.9507 | +0.0505 | +0.0270 |
| `DoS` | 1,136 | 0.9810 | 0.9102 | 0.9443 | 0.9120 | 0.9304 | -0.0018 | +0.0139 |
| `PortScan` | 532 | 0.7421 | 0.9305 | 0.8257 | 0.7011 | 0.7911 | +0.2293 | +0.0346 |
| `BruteForce` | 150 | 0.7956 | 0.9600 | 0.8701 | 0.9600 | 0.8834 | +0.0000 | -0.0133 |
| `WebAttack` | 150 | 0.7000 | 0.8867 | 0.7824 | 0.8867 | 0.7824 | +0.0000 | +0.0000 |
| `Bot` | 150 | 0.8942 | 0.6200 | 0.7323 | 0.6133 | 0.7510 | +0.0067 | -0.0187 |

## 5. Predicted Class Distribution (Global Test)

| Class | True Support | FedGuard Predicted | FedAvg Predicted |
|---|---:|---:|---:|
| `BENIGN` | 12,129 | 12,080 | 12,351 |
| `DDoS` | 753 | 724 | 686 |
| `DoS` | 1,136 | 1,054 | 1,091 |
| `PortScan` | 532 | 667 | 411 |
| `BruteForce` | 150 | 181 | 176 |
| `WebAttack` | 150 | 190 | 190 |
| `Bot` | 150 | 104 | 95 |

## 6. FedGuard Confusion Matrix (Global Test)

| True \ Pred | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BENIGN`** | 11,846 | 0 | 12 | 172 | 31 | 57 | 11 |
| **`DDoS`** | 24 | 722 | 7 | 0 | 0 | 0 | 0 |
| **`DoS`** | 101 | 0 | 1,034 | 0 | 1 | 0 | 0 |
| **`PortScan`** | 35 | 2 | 0 | 495 | 0 | 0 | 0 |
| **`BruteForce`** | 6 | 0 | 0 | 0 | 144 | 0 | 0 |
| **`WebAttack`** | 11 | 0 | 1 | 0 | 5 | 133 | 0 |
| **`Bot`** | 57 | 0 | 0 | 0 | 0 | 0 | 93 |

## 7. Class-Aware Aggregation Weights vs Standard FedAvg

- **Shared feature-extractor FedAvg weights `p_k`** (from counts `[14458, 13670, 13908, 16169, 11794]`): `[0.2065, 0.1953, 0.1987, 0.231, 0.1685]`
- **Zero-support classes (R1)**: `None`

| Class | Client Train Counts | Contrib. | FedGuard `w_kc` (C0..C4) | FedAvg `p_k` (C0..C4) |
|---|---|---:|---|---|
| **`BENIGN`** | `[12595, 8694, 12491, 13901, 8921]` | 5 | `[0.223, 0.154, 0.221, 0.246, 0.158]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`DDoS`** | `[2, 2936, 263, 305, 7]` | 5 | `[0.001, 0.836, 0.075, 0.087, 0.002]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`DoS`** | `[1651, 611, 6, 931, 2103]` | 5 | `[0.311, 0.115, 0.001, 0.176, 0.397]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`PortScan`** | `[2, 1207, 552, 697, 24]` | 5 | `[0.001, 0.486, 0.222, 0.281, 0.010]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`BruteForce`** | `[83, 161, 43, 61, 352]` | 5 | `[0.119, 0.230, 0.061, 0.087, 0.503]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`WebAttack`** | `[22, 57, 99, 136, 386]` | 5 | `[0.031, 0.081, 0.141, 0.194, 0.551]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |
| **`Bot`** | `[103, 4, 454, 138, 1]` | 5 | `[0.147, 0.006, 0.649, 0.197, 0.001]` | `[0.207, 0.195, 0.199, 0.231, 0.168]` |

## 8. Resource Usage

- **Total runtime**: `54.72 s` (local train: `47.93 s`, aggregation: `0.0307 s`)
- **Peak process RSS**: `1361.23 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `44.00 MiB`
