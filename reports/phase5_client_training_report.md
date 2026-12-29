# FedGuard — Phase 5 Independent Client Local Training Report (`full`, α=`0.5`)

> **Scope**: Five clients trained **independently and sequentially** from the **exact same global initialization**. No aggregation (FedAvg / FedGuard) is performed in Phase 5.

## 1. Run Summary

- **Dataset source**: `full`
- **Dirichlet alpha**: `0.5` | **Num clients**: `5`
- **Local epochs**: `1` | **Batch size**: `32` | **Device**: `cuda`
- **Common global init SHA-256**: `8271e17c449d2999a59097cb9086eb4f0536640bbd9d56d4c95d5c656c6183b0`
- **All clients started from identical init hash**: `True`
- **All clients changed weights**: `True` (unique final hashes: `5` / `5`)
- **All client models compatible**: `True`
- **Total runtime**: `228.92 s`
- **Peak process RSS**: `2774.53 MiB`
- **Peak GPU VRAM allocated / reserved**: `22.80 MiB` / `46.00 MiB`

## 2. Per-Client Summary

| Client | Train Rows | Val Rows | Train Loss | Val Loss | Val Acc | Val Macro-F1 (present) | Val Macro-F1 (all 7) | L2 Delta vs Init | Runtime (s) | Missing Train | Zero-Support Val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `client_0` | 197,657 | 12,015 | 0.0913 | 0.0590 | 0.9744 | 0.7194 | 0.7194 | 21.8237 | 32.6 | None | None |
| `client_1` | 120,133 | 48,541 | 0.1113 | 0.0821 | 0.9719 | 0.5767 | 0.5767 | 17.8662 | 17.4 | None | None |
| `client_2` | 425,082 | 182,093 | 0.0436 | 0.3253 | 0.9348 | 0.4877 | 0.4180 | 43.5299 | 53.5 | None | WebAttack |
| `client_3` | 837,431 | 113,625 | 0.0427 | 0.0225 | 0.9951 | 0.5119 | 0.5119 | 52.8962 | 101.3 | None | None |
| `client_4` | 168,322 | 18,368 | 0.1057 | 0.1217 | 0.9684 | 0.6812 | 0.6812 | 20.5466 | 21.2 | None | None |

## 3. Per-Client Model Weight Hashes

| Client | Init Hash (prefix) | Final Hash (prefix) | FE L2 Δ | Head L2 Δ | Checkpoint |
|---|---|---|---:|---:|---|
| `client_0` | `8271e17c449d2999` | `5c439fb541e3b555` | 21.5663 | 3.3421 | `models/phase5/alpha_0.5/client_0.pt` |
| `client_1` | `8271e17c449d2999` | `1d53d9d3b7954c0c` | 17.7027 | 2.4114 | `models/phase5/alpha_0.5/client_1.pt` |
| `client_2` | `8271e17c449d2999` | `d210d2e0dd5ce9c8` | 43.3412 | 4.0488 | `models/phase5/alpha_0.5/client_2.pt` |
| `client_3` | `8271e17c449d2999` | `533ed361c55699f7` | 52.4092 | 7.1614 | `models/phase5/alpha_0.5/client_3.pt` |
| `client_4` | `8271e17c449d2999` | `31900bfaadcadf75` | 20.2695 | 3.3629 | `models/phase5/alpha_0.5/client_4.pt` |

## 4. Per-Class Validation F1 per Client (Support in Parentheses)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 0.984 (9,482) | 0.984 (43,332) | 0.963 (149,933) | 0.997 (108,136) | 0.021 (6) |
| `DDoS` | 0.976 (390) | 0.968 (107) | 0.411 (682) | 0.988 (4,499) | 0.999 (13,524) |
| `DoS` | 0.949 (1,815) | 0.932 (4,575) | 0.862 (20,485) | 0.635 (255) | 0.944 (1,899) |
| `PortScan` | 0.782 (208) | 0.212 (94) | 0.691 (10,926) | 0.000 (2) | 0.984 (2,308) |
| `BruteForce` | 0.943 (104) | 0.941 (390) | 0.000 (12) | 0.963 (614) | 0.874 (253) |
| `WebAttack` | 0.000 (8) | 0.000 (41) | N/A (0) | 0.000 (114) | 0.946 (155) |
| `Bot` | 0.400 (8) | 0.000 (2) | 0.000 (55) | 0.000 (5) | 0.000 (223) |

## 5. Parameter Delta per Classifier Head Class Row (L2 Norm)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 0.5378 | 0.5288 | 0.7653 | 0.8491 | 0.6591 |
| `DDoS` | 1.4540 | 0.8530 | 1.1830 | 2.5024 | 1.0617 |
| `DoS` | 0.8250 | 0.6530 | 1.0445 | 1.7227 | 1.0065 |
| `PortScan` | 1.1780 | 0.9125 | 1.6497 | 2.6940 | 1.3026 |
| `BruteForce` | 1.4973 | 1.2396 | 1.8682 | 3.0138 | 1.6868 |
| `WebAttack` | 1.2995 | 0.7437 | 1.8950 | 3.3151 | 1.1240 |
| `Bot` | 1.6634 | 1.2077 | 1.8744 | 3.7423 | 1.7114 |
