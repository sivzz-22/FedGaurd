# FedGuard — Phase 7 Class-Aware Federated Aggregation Report (`full`, α=`0.5`)

> **Fairness Parity**: Exact same CNN architecture, seed (`42`), initial global hash, optimizer (`AdamW`), learning rate (`0.001`), batch size (`32`), local epochs (`1`), communication rounds (`5`), and Phase 3 partitions as Phase 6 FedAvg. Test set evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.

## 1. Run Summary & Integrity

- **Dataset source**: `full` | **Alpha**: `0.5` | **Clients**: `5`
- **Rounds**: `5` | **Local epochs**: `1` | **Batch size**: `32`
- **Initial global SHA-256**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **Exact init hash match with Phase 6 FedAvg**: `True`
- **Best validation round**: `R5`
- **All rounds client init == global hash**: `True`
- **All rounds global weights changed**: `True`
- **All rounds client/global states unmutated**: `True`
- **All shared & class-aware weights valid**: `True`
- **Best / Final checkpoints**: `models/phase7/alpha_0.5/best_global.pt` / `models/phase7/alpha_0.5/final_global.pt`

## 2. Round-by-Round Global Validation Comparison

| Round | FedGuard Loss | FedGuard Acc | FedGuard Macro-F1 | FedGuard W-F1 | FedAvg Macro-F1 | Δ Macro-F1 (FG − FA) |
|---:|---:|---:|---:|---:|---:|---:|
| R1 | 0.1073 | 0.9661 | 0.5229 | 0.9626 | 0.5274 | -0.0045 |
| R2 | 0.0454 | 0.9819 | 0.6735 | 0.9802 | 0.6679 | +0.0056 |
| R3 | 0.0368 | 0.9831 | 0.6823 | 0.9819 | 0.6789 | +0.0033 |
| R4 | 0.0358 | 0.9836 | 0.6835 | 0.9824 | 0.6786 | +0.0049 |
| R5 | 0.0331 | 0.9841 | 0.7540 | 0.9834 | 0.6810 | +0.0730 |

## 3. Global Test Comparison (Best Validation Checkpoints)

| Method | Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| FedAvg (Phase 6, R5) | `full` test | 0.0426 | 0.9817 | 0.7018 | 0.6624 | 0.6804 | 0.9803 |
| **FedGuard (Phase 7, R5)** | `full` test | 0.0328 | 0.9840 | 0.9763 | 0.7278 | 0.7591 | 0.9833 |

- **Measured Δ Macro-F1 (FedGuard − FedAvg, global test)**: **`+0.0787`**
- **Measured Δ Accuracy (FedGuard − FedAvg, global test)**: **`+0.0023`**
- **Measured Δ Weighted-F1 (FedGuard − FedAvg, global test)**: **`+0.0030`**

> **Note**: Phase 4 Centralized CNN was trained on `dev_100k` (not `full`), so it is intentionally omitted from the `full` global test table above to prevent comparing mismatched datasets. Fair full-dataset centralized CNN vs FedAvg vs FedGuard comparison will run in Phase 8.

## 4. Per-Class Global Test Metrics (FedGuard vs FedAvg)

| Class | Support | FG Prec | FG Rec | FG F1 | FA Rec | FA F1 | Δ Recall (FG−FA) | Δ F1 (FG−FA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BENIGN` | 310,882 | 0.9861 | 0.9949 | 0.9905 | 0.9976 | 0.9891 | -0.0028 | +0.0014 |
| `DDoS` | 19,202 | 0.9994 | 0.9870 | 0.9931 | 0.9849 | 0.9921 | +0.0020 | +0.0011 |
| `DoS` | 29,013 | 0.9953 | 0.9523 | 0.9733 | 0.9354 | 0.9645 | +0.0169 | +0.0088 |
| `PortScan` | 13,538 | 0.8861 | 0.8363 | 0.8605 | 0.7559 | 0.8400 | +0.0804 | +0.0205 |
| `BruteForce` | 1,373 | 0.9766 | 0.9731 | 0.9748 | 0.9629 | 0.9774 | +0.0102 | -0.0026 |
| `WebAttack` | 318 | 1.0000 | 0.0031 | 0.0063 | 0.0000 | 0.0000 | +0.0031 | +0.0063 |
| `Bot` | 293 | 0.9903 | 0.3481 | 0.5152 | 0.0000 | 0.0000 | +0.3481 | +0.5152 |

## 5. Predicted Class Distribution (Global Test)

| Class | True Support | FedGuard Predicted | FedAvg Predicted |
|---|---:|---:|---:|
| `BENIGN` | 310,882 | 313,648 | 316,270 |
| `DDoS` | 19,202 | 18,964 | 18,926 |
| `DoS` | 29,013 | 27,758 | 27,261 |
| `PortScan` | 13,538 | 12,777 | 10,830 |
| `BruteForce` | 1,373 | 1,368 | 1,332 |
| `WebAttack` | 318 | 1 | 0 |
| `Bot` | 293 | 103 | 0 |

## 6. FedGuard Confusion Matrix (Global Test)

| True \ Pred | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BENIGN`** | 309,283 | 12 | 128 | 1,452 | 6 | 0 | 1 |
| **`DDoS`** | 250 | 18,952 | 0 | 0 | 0 | 0 | 0 |
| **`DoS`** | 1,365 | 0 | 27,628 | 3 | 17 | 0 | 0 |
| **`PortScan`** | 2,215 | 0 | 0 | 11,322 | 1 | 0 | 0 |
| **`BruteForce`** | 36 | 0 | 1 | 0 | 1,336 | 0 | 0 |
| **`WebAttack`** | 308 | 0 | 1 | 0 | 8 | 1 | 0 |
| **`Bot`** | 191 | 0 | 0 | 0 | 0 | 0 | 102 |

## 7. Class-Aware Aggregation Weights vs Standard FedAvg

- **Shared feature-extractor FedAvg weights `p_k`** (from counts `[197657, 120133, 425082, 837431, 168322]`): `[0.113, 0.0687, 0.2431, 0.4789, 0.0963]`
- **Zero-support classes (R1)**: `None`

| Class | Client Train Counts | Contrib. | FedGuard `w_kc` (C0..C4) | FedAvg `p_k` (C0..C4) |
|---|---|---:|---|---|
| **`BENIGN`** | `[162031, 75859, 393210, 717677, 102294]` | 5 | `[0.112, 0.052, 0.271, 0.495, 0.070]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`DDoS`** | `[3139, 13950, 16390, 16378, 39752]` | 5 | `[0.035, 0.156, 0.183, 0.183, 0.444]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`DoS`** | `[26072, 2960, 238, 93266, 12971]` | 5 | `[0.192, 0.022, 0.002, 0.688, 0.096]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`PortScan`** | `[4666, 25524, 14503, 7679, 10807]` | 5 | `[0.074, 0.404, 0.230, 0.122, 0.171]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`BruteForce`** | `[1203, 1606, 59, 2316, 1222]` | 5 | `[0.188, 0.251, 0.009, 0.362, 0.191]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`WebAttack`** | `[3, 135, 137, 114, 1097]` | 5 | `[0.002, 0.091, 0.092, 0.077, 0.738]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |
| **`Bot`** | `[543, 99, 545, 1, 179]` | 5 | `[0.397, 0.072, 0.399, 0.001, 0.131]` | `[0.113, 0.069, 0.243, 0.479, 0.096]` |

## 8. Resource Usage

- **Total runtime**: `1130.44 s` (local train: `1110.16 s`, aggregation: `0.0399 s`)
- **Peak process RSS**: `2703.45 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `46.00 MiB`
