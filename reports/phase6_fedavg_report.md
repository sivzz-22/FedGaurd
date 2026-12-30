# FedGuard — Phase 6 Standard FedAvg Baseline Report (`full`, α=`0.5`)

> **Scope**: Standard sample-count-weighted Federated Averaging (`FedAvg`) baseline with full 5-client participation. **No class-aware aggregation** is used in Phase 6. The global test set was evaluated **once** on the checkpoint selected strictly by global validation `macro_f1`.

## 1. Configuration & Integrity Summary

- **Dataset source**: `full` | **Alpha**: `0.5` | **Clients**: `5`
- **Rounds**: `5` | **Local epochs**: `1` | **Batch size**: `32`
- **Optimizer**: `adamw` (`lr=0.001`, `wd=0.0001`, fresh optimizer per client per round)
- **Seed**: `42` | **Device**: `cuda`
- **Best validation round**: `R5`
- **Initial global hash**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **All rounds client init == global hash**: `True`
- **All rounds global weights changed**: `True`
- **All rounds client states unmutated**: `True`
- **All rounds weights sum to 1.0**: `True`
- **Sample counts used for `p_k`**: `[197657, 120133, 425082, 837431, 168322]`
- **Normalized FedAvg weights `p_k`**: `[0.113036, 0.068701, 0.243095, 0.478908, 0.09626]`
- **Checkpoints**: `models/phase6/alpha_0.5/best_global.pt` (best val), `models/phase6/alpha_0.5/final_global.pt` (final round)

### BatchNorm Buffer Aggregation Policy

- Floating-point BatchNorm buffers (running_mean, running_var) are weighted-averaged using p_k (an approximation, not equivalent to global recomputation); integer num_batches_tracked buffers use deterministic elementwise max.

## 2. Round-by-Round Global Validation Metrics

| Round | Val Loss | Val Acc | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 | Global L2 Δ | Local Train (s) | Agg (s) | Best? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R1 | 0.0919 | 0.9687 | 0.5497 | 0.5084 | 0.5274 | 0.9653 | 39.4132 | 262.5 | 0.0128 | Yes |
| R2 | 0.0572 | 0.9797 | 0.6965 | 0.6497 | 0.6679 | 0.9776 | 25.1155 | 238.2 | 0.0048 | Yes |
| R3 | 0.0529 | 0.9811 | 0.7027 | 0.6596 | 0.6789 | 0.9796 | 25.0578 | 238.2 | 0.0057 | Yes |
| R4 | 0.0457 | 0.9826 | 0.7012 | 0.6615 | 0.6786 | 0.9810 | 25.6935 | 241.7 | 0.0049 |  |
| R5 | 0.0431 | 0.9819 | 0.7021 | 0.6632 | 0.6810 | 0.9805 | 26.4496 | 236.5 | 0.0053 | Yes |

## 3. Selected Checkpoint: Validation vs One-Time Global Test

| Split | Loss | Accuracy | Macro Prec | Macro Rec | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Global Validation (R5)** | 0.0431 | 0.9819 | 0.7021 | 0.6632 | 0.6810 | 0.9805 |
| **Global Test (single pass, R5)** | 0.0426 | 0.9817 | 0.7018 | 0.6624 | 0.6804 | 0.9803 |

## 4. Per-Class Metrics (Global Test — Selected Best-Val Checkpoint)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `BENIGN` | 0.9807 | 0.9976 | 0.9891 | 310,882 |
| `DDoS` | 0.9993 | 0.9849 | 0.9921 | 19,202 |
| `DoS` | 0.9955 | 0.9354 | 0.9645 | 29,013 |
| `PortScan` | 0.9450 | 0.7559 | 0.8400 | 13,538 |
| `BruteForce` | 0.9925 | 0.9629 | 0.9774 | 1,373 |
| `WebAttack` | 0.0000 | 0.0000 | 0.0000 | 318 |
| `Bot` | 0.0000 | 0.0000 | 0.0000 | 293 |

## 5. Confusion Matrix (Global Test — Selected Best-Val Checkpoint)

| True \ Pred | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BENIGN`** | 310,151 | 13 | 118 | 596 | 4 | 0 | 0 |
| **`DDoS`** | 289 | 18,913 | 0 | 0 | 0 | 0 | 0 |
| **`DoS`** | 1,869 | 0 | 27,138 | 0 | 6 | 0 | 0 |
| **`PortScan`** | 3,302 | 0 | 2 | 10,234 | 0 | 0 | 0 |
| **`BruteForce`** | 49 | 0 | 2 | 0 | 1,322 | 0 | 0 |
| **`WebAttack`** | 317 | 0 | 1 | 0 | 0 | 0 | 0 |
| **`Bot`** | 293 | 0 | 0 | 0 | 0 | 0 | 0 |

## 6. Apples-to-Apples Comparison on Same Global Validation Set

| Model | Loss | Accuracy | Macro-F1 | Weighted-F1 | Notes |
|---|---:|---:|---:|---:|---|
| Phase 5 Independent `client_0` | 0.0608 | 0.9753 | 0.6733 | 0.9740 | Single local model (no FL) |
| Phase 5 Independent `client_1` | 0.0805 | 0.9734 | 0.6639 | 0.9734 | Single local model (no FL) |
| Phase 5 Independent `client_2` | 0.2585 | 0.9491 | 0.4894 | 0.9434 | Single local model (no FL) |
| Phase 5 Independent `client_3` | 0.0811 | 0.9740 | 0.6535 | 0.9707 | Single local model (no FL) |
| Phase 5 Independent `client_4` | 0.0622 | 0.9673 | 0.6875 | 0.9688 | Single local model (no FL) |
| **Phase 6 FedAvg (R5)** | 0.0431 | 0.9819 | 0.6810 | 0.9805 | 5-client sample-weighted |

> **Note**: Phase 4 centralized CNN was trained on `dev_100k` (not `full`), so it is intentionally omitted from the `full` comparison table above. Full-dataset centralized CNN vs FedAvg vs FedGuard comparison will be executed fairly in Phase 8.

## 7. Resource Usage

- **Total experiment runtime**: `1238.38 s`
- **Total local training runtime**: `1217.13 s`
- **Total aggregation runtime**: `0.0335 s`
- **Peak process RSS**: `2832.47 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `46.00 MiB`

