# FedGuard — Phase 5 Independent Client Local Training Report (`dev_100k`, α=`0.5`)

> **Scope**: Five clients trained **independently and sequentially** from the **exact same global initialization**. No aggregation (FedAvg / FedGuard) is performed in Phase 5.

## 1. Run Summary

- **Dataset source**: `dev_100k`
- **Dirichlet alpha**: `0.5` | **Num clients**: `5`
- **Local epochs**: `1` | **Batch size**: `32` | **Device**: `cuda`
- **Common global init SHA-256**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **All clients started from identical init hash**: `True`
- **All clients changed weights**: `True` (unique final hashes: `5` / `5`)
- **All client models compatible**: `True`
- **Total runtime**: `12.62 s`
- **Peak process RSS**: `1489.12 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `44.00 MiB`

## 2. Per-Client Summary

| Client | Train Rows | Val Rows | Train Loss | Val Loss | Val Acc | Val Macro-F1 (present) | Val Macro-F1 (all 7) | L2 Delta vs Init | Runtime (s) | Missing Train | Zero-Support Val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `client_0` | 14,458 | 1,109 | 0.1939 | 1.1148 | 0.7592 | 0.2425 | 0.2425 | 10.9674 | 2.3 | None | None |
| `client_1` | 13,670 | 3,606 | 0.2840 | 0.1483 | 0.9542 | 0.5676 | 0.5676 | 12.2717 | 1.9 | None | None |
| `client_2` | 13,908 | 8,536 | 0.2659 | 0.6881 | 0.8832 | 0.3370 | 0.3370 | 12.0515 | 1.9 | None | None |
| `client_3` | 16,169 | 917 | 0.2702 | 0.5066 | 0.8790 | 0.5272 | 0.5272 | 12.1262 | 2.2 | None | None |
| `client_4` | 11,794 | 832 | 0.2762 | 0.8722 | 0.7897 | 0.5200 | 0.4457 | 11.5727 | 1.5 | None | Bot |

## 3. Per-Client Model Weight Hashes

| Client | Init Hash (prefix) | Final Hash (prefix) | FE L2 Δ | Head L2 Δ | Checkpoint |
|---|---|---|---:|---:|---|
| `client_0` | `8271e17c449d2999` | `dd6c62f2af1311d7` | 10.9270 | 0.9404 | `models/phase5/dev_100k_alpha_0.5/client_0.pt` |
| `client_1` | `8271e17c449d2999` | `7da73bff5e26d748` | 12.2225 | 1.0978 | `models/phase5/dev_100k_alpha_0.5/client_1.pt` |
| `client_2` | `8271e17c449d2999` | `b5077808895c7203` | 12.0107 | 0.9905 | `models/phase5/dev_100k_alpha_0.5/client_2.pt` |
| `client_3` | `8271e17c449d2999` | `661f3560751ced29` | 12.0757 | 1.1062 | `models/phase5/dev_100k_alpha_0.5/client_3.pt` |
| `client_4` | `8271e17c449d2999` | `1369b08e962cf1fb` | 11.5252 | 1.0482 | `models/phase5/dev_100k_alpha_0.5/client_4.pt` |

## 4. Per-Class Validation F1 per Client (Support in Parentheses)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 0.859 (626) | 0.976 (3,417) | 0.960 (7,231) | 0.833 (277) | 0.870 (578) |
| `DDoS` | 0.000 (124) | 0.701 (69) | 0.540 (278) | 0.961 (281) | 0.000 (1) |
| `DoS` | 0.838 (238) | 0.833 (56) | 0.000 (724) | 0.945 (64) | 0.911 (54) |
| `PortScan` | 0.000 (1) | 0.463 (23) | 0.637 (163) | 0.951 (232) | 0.000 (113) |
| `BruteForce` | 0.000 (39) | 1.000 (1) | 0.000 (19) | 0.000 (7) | 0.539 (84) |
| `WebAttack` | 0.000 (7) | 0.000 (22) | 0.000 (118) | 0.000 (1) | 0.800 (2) |
| `Bot` | 0.000 (74) | 0.000 (18) | 0.222 (3) | 0.000 (55) | N/A (0) |

## 5. Parameter Delta per Classifier Head Class Row (L2 Norm)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 0.1961 | 0.2648 | 0.2159 | 0.2213 | 0.2615 |
| `DDoS` | 0.4257 | 0.5063 | 0.3740 | 0.4692 | 0.4163 |
| `DoS` | 0.2628 | 0.3536 | 0.4408 | 0.2637 | 0.2737 |
| `PortScan` | 0.5977 | 0.5708 | 0.5066 | 0.6307 | 0.3433 |
| `BruteForce` | 0.2424 | 0.2855 | 0.2571 | 0.2603 | 0.5036 |
| `WebAttack` | 0.3061 | 0.2845 | 0.3904 | 0.3651 | 0.3386 |
| `Bot` | 0.2932 | 0.5151 | 0.3536 | 0.5349 | 0.5441 |
