# FedGuard — Phase 3 Non-IID Client Partitioning Report

- **Dataset source**: `full` (`data\processed`)
- **Number of clients**: 5
- **Default alpha**: `0.5`
- **Generated alphas**: `1.0`, `0.5`, `0.1`
- **Base seed**: `42` (val offset `+1000`, test offset `+2000`)
- **Full dataset copied into RAM**: **No** (index-based access over `mmap_mode='r'`)
- **Peak process RSS**: 91.34 MiB
- **Runtime**: 7.93 s

## 1. Alpha Heterogeneity Comparison (Training Split)

| Alpha | Client Sizes | Size CV | Mean JS Div. | Mean TV Dist. | Missing Class Slots | Retries | Reproducible |
|---:|---|---:|---:|---:|---:|---:|---|
| `1.0` | `[497442, 257264, 126365, 512583, 354971]` | 0.4179 | 0.0295 | 0.1253 | 0 | 0 | Yes |
| `0.5` | `[197657, 120133, 425082, 837431, 168322]` | 0.7590 | 0.0430 | 0.1379 | 0 | 0 | Yes |
| `0.1` | `[11368, 49806, 236146, 1378833, 72472]` | 1.4876 | 0.3873 | 0.5048 | 6 | 0 | Yes |

## 2. Per-Alpha Training Split Details

### Alpha = `1.0`

#### Client Class Counts

| Client | Total | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | Missing Classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `client_0` | 497,442 | 467,578 | 10,539 | 8,752 | 7,472 | 2,423 | 585 | 93 | None |
| `client_1` | 257,264 | 187,675 | 17,093 | 49,371 | 1,738 | 935 | 379 | 73 | None |
| `client_2` | 126,365 | 68,778 | 20,060 | 17,258 | 17,918 | 1,735 | 5 | 611 | None |
| `client_3` | 512,583 | 445,324 | 7,046 | 39,384 | 19,602 | 439 | 452 | 336 | None |
| `client_4` | 354,971 | 281,716 | 34,871 | 20,742 | 16,449 | 874 | 65 | 254 | None |

#### Client Class Composition (%)

| Client | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | JS Div. vs Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `client_0` | 94.00% | 2.12% | 1.76% | 1.50% | 0.49% | 0.12% | 0.02% | 0.0253 |
| `client_1` | 72.95% | 6.64% | 19.19% | 0.68% | 0.36% | 0.15% | 0.03% | 0.0293 |
| `client_2` | 54.43% | 15.87% | 13.66% | 14.18% | 1.37% | 0.00% | 0.48% | 0.0763 |
| `client_3` | 86.88% | 1.37% | 7.68% | 3.82% | 0.09% | 0.09% | 0.07% | 0.0093 |
| `client_4` | 79.36% | 9.82% | 5.84% | 4.63% | 0.25% | 0.02% | 0.07% | 0.0074 |

#### Share of Each Global Class Assigned to Each Client (%)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 32.22% | 12.93% | 4.74% | 30.69% | 19.41% |
| `DDoS` | 11.76% | 19.08% | 22.39% | 7.86% | 38.91% |
| `DoS` | 6.46% | 36.43% | 12.74% | 29.06% | 15.31% |
| `PortScan` | 11.83% | 2.75% | 28.36% | 31.03% | 26.04% |
| `BruteForce` | 37.82% | 14.60% | 27.08% | 6.85% | 13.64% |
| `WebAttack` | 39.37% | 25.50% | 0.34% | 30.42% | 4.37% |
| `Bot` | 6.80% | 5.34% | 44.70% | 24.58% | 18.58% |

### Alpha = `0.5`

#### Client Class Counts

| Client | Total | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | Missing Classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `client_0` | 197,657 | 162,031 | 3,139 | 26,072 | 4,666 | 1,203 | 3 | 543 | None |
| `client_1` | 120,133 | 75,859 | 13,950 | 2,960 | 25,524 | 1,606 | 135 | 99 | None |
| `client_2` | 425,082 | 393,210 | 16,390 | 238 | 14,503 | 59 | 137 | 545 | None |
| `client_3` | 837,431 | 717,677 | 16,378 | 93,266 | 7,679 | 2,316 | 114 | 1 | None |
| `client_4` | 168,322 | 102,294 | 39,752 | 12,971 | 10,807 | 1,222 | 1,097 | 179 | None |

#### Client Class Composition (%)

| Client | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | JS Div. vs Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `client_0` | 81.98% | 1.59% | 13.19% | 2.36% | 0.61% | 0.00% | 0.27% | 0.0142 |
| `client_1` | 63.15% | 11.61% | 2.46% | 21.25% | 1.34% | 0.11% | 0.08% | 0.0815 |
| `client_2` | 92.50% | 3.86% | 0.06% | 3.41% | 0.01% | 0.03% | 0.13% | 0.0408 |
| `client_3` | 85.70% | 1.96% | 11.14% | 0.92% | 0.28% | 0.01% | 0.00% | 0.0145 |
| `client_4` | 60.77% | 23.62% | 7.71% | 6.42% | 0.73% | 0.65% | 0.11% | 0.0640 |

#### Share of Each Global Class Assigned to Each Client (%)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 11.17% | 5.23% | 27.10% | 49.46% | 7.05% |
| `DDoS` | 3.50% | 15.57% | 18.29% | 18.28% | 44.36% |
| `DoS` | 19.24% | 2.18% | 0.18% | 68.83% | 9.57% |
| `PortScan` | 7.39% | 40.40% | 22.96% | 12.15% | 17.11% |
| `BruteForce` | 18.78% | 25.07% | 0.92% | 36.15% | 19.08% |
| `WebAttack` | 0.20% | 9.08% | 9.22% | 7.67% | 73.82% |
| `Bot` | 39.72% | 7.24% | 39.87% | 0.07% | 13.09% |

### Alpha = `0.1`

#### Client Class Counts

| Client | Total | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | Missing Classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `client_0` | 11,368 | 4,286 | 6 | 4,865 | 465 | 267 | 1,479 | 0 | Bot |
| `client_1` | 49,806 | 96 | 5,493 | 0 | 43,380 | 687 | 0 | 150 | DoS, WebAttack |
| `client_2` | 236,146 | 210,461 | 9,098 | 0 | 16,349 | 0 | 3 | 235 | DoS, BruteForce |
| `client_3` | 1,378,833 | 1,235,798 | 9,080 | 130,426 | 2,985 | 283 | 3 | 258 | None |
| `client_4` | 72,472 | 430 | 65,932 | 216 | 0 | 5,169 | 1 | 724 | PortScan |

#### Client Class Composition (%)

| Client | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot | JS Div. vs Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `client_0` | 37.70% | 0.05% | 42.80% | 4.09% | 2.35% | 13.01% | 0.00% | 0.2512 |
| `client_1` | 0.19% | 11.03% | 0.00% | 87.10% | 1.38% | 0.00% | 0.30% | 0.8000 |
| `client_2` | 89.12% | 3.85% | 0.00% | 6.92% | 0.00% | 0.00% | 0.10% | 0.0462 |
| `client_3` | 89.63% | 0.66% | 9.46% | 0.22% | 0.02% | 0.00% | 0.02% | 0.0307 |
| `client_4` | 0.59% | 90.98% | 0.30% | 0.00% | 7.13% | 0.00% | 1.00% | 0.8084 |

#### Share of Each Global Class Assigned to Each Client (%)

| Class | client_0 | client_1 | client_2 | client_3 | client_4 |
|---|---:|---:|---:|---:|---:|
| `BENIGN` | 0.30% | 0.01% | 14.50% | 85.16% | 0.03% |
| `DDoS` | 0.01% | 6.13% | 10.15% | 10.13% | 73.58% |
| `DoS` | 3.59% | 0.00% | 0.00% | 96.25% | 0.16% |
| `PortScan` | 0.74% | 68.66% | 25.88% | 4.72% | 0.00% |
| `BruteForce` | 4.17% | 10.72% | 0.00% | 4.42% | 80.69% |
| `WebAttack` | 99.53% | 0.00% | 0.20% | 0.20% | 0.07% |
| `Bot` | 0.00% | 10.97% | 17.19% | 18.87% | 52.96% |

## 3. Reproducibility Verification (SHA-256)

- **α = `1.0`** (effective seed `42`): exact match = `True`, SHA-256 = `3957a33ebe091addf4271728172cf5152ab8eeb3066453441c4bbbda2a174a92`
- **α = `0.5`** (effective seed `42`): exact match = `True`, SHA-256 = `d678ab6d26a511bcfb237d3b206364401b80d64485b832f77a0d67729575e5a5`
- **α = `0.1`** (effective seed `42`): exact match = `True`, SHA-256 = `85aa44739e690a6c0a05cc542a0f71b0f32883b42dc76e9d30a7888dd090631d`

## 4. Generated Visualizations

- `reports/figures/client_class_distribution_alpha_0.5.png`
- `reports/figures/client_class_percentage_alpha_comparison.png`
- `reports/figures/client_total_samples_alpha_comparison.png`
- `reports/figures/client_class_share_heatmap_alpha_comparison.png`
