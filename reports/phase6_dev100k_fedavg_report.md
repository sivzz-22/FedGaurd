# FedGuard — Phase 6 Standard FedAvg Baseline Report (`dev_100k`, α=`0.5`)

> **Scope**: Standard sample-count-weighted Federated Averaging (`FedAvg`) baseline with full 5-client participation. **No class-aware aggregation** is used in Phase 6. The global test set was evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.

## 1. Configuration & Integrity Summary

- **Dataset source**: `dev_100k` | **Alpha**: `0.5` | **Clients**: `5`
- **Rounds**: `5` | **Local epochs**: `1` | **Batch size**: `32`
- **Optimizer**: `adamw` (`lr=0.001`, `wd=0.0001`, fresh optimizer per client per round)
- **Seed**: `42` | **Device**: `cuda`
- **Best validation round**: `R5`
- **Initial global hash**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **All rounds client init == global hash**: `True`
- **All rounds global weights changed**: `True`
- **All rounds client states unmutated**: `True`
- **All rounds weights sum to 1.0**: `True`
- **Sample counts used for `p_k`**: `[14458, 13670, 13908, 16169, 11794]`
- **Normalized FedAvg weights `p_k`**: `[0.206546, 0.195289, 0.198689, 0.230989, 0.168488]`
- **Checkpoints**: `models/phase6/dev_100k_alpha_0.5/best_global.pt` (best val), `models/phase6/dev_100k_alpha_0.5/final_global.pt` (final round)

### BatchNorm Buffer Aggregation Policy

- Floating-point BatchNorm buffers (running_mean, running_var) are weighted-averaged using p_k (an approximation, not equivalent to global recomputation); integer num_batches_tracked buffers use deterministic elementwise max.

## 2. Round-by-Round Global Validation Metrics

| Round | Val Loss | Val Acc | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 | Global L2 Δ | Local Train (s) | Agg (s) | Best? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | 0.3825 | 0.8708 | 0.2229 | 0.2603 | 0.2401 | 0.8181 | 10.7323 | 13.2 | 0.0117 | Yes |
| R2 | 0.1868 | 0.9267 | 0.7757 | 0.6384 | 0.6797 | 0.9147 | 3.8299 | 8.9 | 0.0046 | Yes |
| R3 | 0.1334 | 0.9484 | 0.7333 | 0.7636 | 0.7440 | 0.9436 | 2.6643 | 8.7 | 0.0047 | Yes |
| R4 | 0.1091 | 0.9503 | 0.7761 | 0.7358 | 0.7415 | 0.9427 | 2.4783 | 10.4 | 0.0051 |  |
| R5 | 0.0980 | 0.9625 | 0.8979 | 0.8539 | 0.8644 | 0.9615 | 2.4129 | 9.9 | 0.0046 | Yes |

## 3. Selected Checkpoint: Validation vs One-Time Global Test

| Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Global Validation (R5)** | 0.0980 | 0.9625 | 0.8979 | 0.8539 | 0.8644 | 0.9615 |
| **Global Test (single pass, R5)** | 0.0982 | 0.9637 | 0.9017 | 0.8529 | 0.8670 | 0.9627 |

## 4. Per-Class Metrics (Global Test — Selected Best-Val Checkpoint)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `BENIGN` | 0.9710 | 0.9888 | 0.9798 | 12,129 |
| `DDoS` | 0.9971 | 0.9084 | 0.9507 | 753 |
| `DoS` | 0.9496 | 0.9120 | 0.9304 | 1,136 |
| `PortScan` | 0.9075 | 0.7011 | 0.7911 | 532 |
| `BruteForce` | 0.8182 | 0.9600 | 0.8834 | 150 |
| `WebAttack` | 0.7000 | 0.8867 | 0.7824 | 150 |
| `Bot` | 0.9684 | 0.6133 | 0.7510 | 150 |

## 5. Confusion Matrix (Global Test — Selected Best-Val Checkpoint)

| True \ Pred | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BENIGN`** | 11,993 | 0 | 12 | 38 | 26 | 57 | 3 |
| **`DDoS`** | 27 | 684 | 42 | 0 | 0 | 0 | 0 |
| **`DoS`** | 99 | 0 | 1,036 | 0 | 1 | 0 | 0 |
| **`PortScan`** | 157 | 2 | 0 | 373 | 0 | 0 | 0 |
| **`BruteForce`** | 6 | 0 | 0 | 0 | 144 | 0 | 0 |
| **`WebAttack`** | 11 | 0 | 1 | 0 | 5 | 133 | 0 |
| **`Bot`** | 58 | 0 | 0 | 0 | 0 | 0 | 92 |

## 6. Apples-to-Apples Comparison on Same Global Validation Set

| Model | Loss | Accuracy | Macro-F1 | Weighted-F1 | Notes |
|---|---:|---:|---:|---:|---|
| Phase 4 Centralized CNN (`dev_100k`) | 0.0661 | 0.9748 | 0.9098 | 0.9748 | Same `dev_100k` val set |
| Phase 5 Independent `client_0` | 0.6390 | 0.8729 | 0.2468 | 0.8205 | Single local model (no FL) |
| Phase 5 Independent `client_1` | 0.2713 | 0.9253 | 0.5761 | 0.9144 | Single local model (no FL) |
| Phase 5 Independent `client_2` | 0.6762 | 0.8724 | 0.3898 | 0.8284 | Single local model (no FL) |
| Phase 5 Independent `client_3` | 0.1864 | 0.9407 | 0.5224 | 0.9265 | Single local model (no FL) |
| Phase 5 Independent `client_4` | 0.7432 | 0.8826 | 0.4367 | 0.8374 | Single local model (no FL) |
| **Phase 6 FedAvg (R5)** | 0.0980 | 0.9625 | 0.8644 | 0.9615 | 5-client sample-weighted |

## 7. Resource Usage

- **Total experiment runtime**: `58.13 s`
- **Total local training runtime**: `51.23 s`
- **Total aggregation runtime**: `0.0307 s`
- **Peak process RSS**: `1377.04 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `44.00 MiB`

