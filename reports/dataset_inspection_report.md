# FedGuard — Phase 1 Dataset Inspection Report

Source: `c01dsnap/CIC-IDS2017` (Hugging Face)

## 1. Overall Summary

- **Files inspected**: 8
- **Total raw CSV size**: 843.66 MiB
- **Total rows**: 2,830,743
- **Columns per file**: 79
- **Columns with leading/trailing whitespace**: 65
- **Raw duplicate column names**: `{'Fwd Header Length': 2}`
- **Schema mismatches across files**: 0
- **Global exact duplicate rows (128-bit hash)**: 308,381 (10.894%)
- **Global unique rows**: 2,522,362
- **Total NaN cells**: 1,358
- **Total +Inf cells**: 4,376
- **Total -Inf cells**: 0
- **Unique raw label strings**: 15
- **Constant features (min == max)**: 8

## 2. Per-File Breakdown

| File | Size (MiB) | Encoding | Rows | Cols | NaNs | Infs | Within-File Dups | Classes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 73.55 | utf-8 | 225,745 | 79 | 4 | 64 | 2,633 | 2 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 73.34 | utf-8 | 286,467 | 79 | 15 | 727 | 72,353 | 2 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 55.62 | utf-8 | 191,033 | 79 | 28 | 216 | 6,888 | 2 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 168.73 | utf-8 | 529,918 | 79 | 64 | 810 | 26,935 | 1 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 79.25 | utf-8 | 288,602 | 79 | 18 | 396 | 35,630 | 2 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 49.61 | utf-8 | 170,366 | 79 | 20 | 250 | 6,066 | 4 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 128.82 | utf-8 | 445,909 | 79 | 201 | 327 | 24,065 | 3 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 214.74 | utf-8 | 692,703 | 79 | 1,008 | 1,586 | 81,909 | 6 |

## 3. Raw Class Distribution (Combined)

| Raw Label | Count | % of Total | Contains Non-ASCII |
|---|---:|---:|---|
| `BENIGN` | 2,273,097 | 80.3004% | No |
| `DoS Hulk` | 231,073 | 8.1630% | No |
| `PortScan` | 158,930 | 5.6144% | No |
| `DDoS` | 128,027 | 4.5227% | No |
| `DoS GoldenEye` | 10,293 | 0.3636% | No |
| `FTP-Patator` | 7,938 | 0.2804% | No |
| `SSH-Patator` | 5,897 | 0.2083% | No |
| `DoS slowloris` | 5,796 | 0.2048% | No |
| `DoS Slowhttptest` | 5,499 | 0.1943% | No |
| `Bot` | 1,966 | 0.0695% | No |
| `Web Attack � Brute Force` | 1,507 | 0.0532% | Yes |
| `Web Attack � XSS` | 652 | 0.0230% | Yes |
| `Infiltration` | 36 | 0.0013% | No |
| `Web Attack � Sql Injection` | 21 | 0.0007% | Yes |
| `Heartbleed` | 11 | 0.0004% | No |

### Non-ASCII Label Representations

- `'Web Attack � Brute Force'` (count: 1,507)
- `'Web Attack � XSS'` (count: 652)
- `'Web Attack � Sql Injection'` (count: 21)

## 4. Data Quality Findings

### 4.1 Columns with NaN Values (1)

- `Flow Bytes/s`: 1,358

### 4.2 Columns with +Inf Values (2)

- `Flow Packets/s`: 2,867
- `Flow Bytes/s`: 1,509

### 4.3 Columns with -Inf Values (0)

- None

### 4.4 Constant Features (8)

- `Bwd Avg Bulk Rate` (value: 0.0)
- `Bwd Avg Bytes/Bulk` (value: 0.0)
- `Bwd Avg Packets/Bulk` (value: 0.0)
- `Bwd PSH Flags` (value: 0.0)
- `Bwd URG Flags` (value: 0.0)
- `Fwd Avg Bulk Rate` (value: 0.0)
- `Fwd Avg Bytes/Bulk` (value: 0.0)
- `Fwd Avg Packets/Bulk` (value: 0.0)

### 4.5 Non-Numeric / Unparseable Feature Values (0)

- None (all non-Label columns parsed as numeric).

### 4.6 Identifier / Port / Time Candidate Columns (1)

- `Destination Port`

### 4.7 Columns with Negative Values (Top 20)

- `Init_Win_bytes_backward`: 1,441,552 negative values (min: -1.0)
- `Init_Win_bytes_forward`: 1,001,189 negative values (min: -1.0)
- `Flow IAT Min`: 2,891 negative values (min: -14.0)
- `Flow Duration`: 115 negative values (min: -13.0)
- `Flow Packets/s`: 115 negative values (min: -2000000.0)
- `Flow IAT Mean`: 115 negative values (min: -13.0)
- `Flow IAT Max`: 115 negative values (min: -13.0)
- `Flow Bytes/s`: 85 negative values (min: -261000000.0)
- `Fwd Header Length`: 35 negative values (min: -32212234632.0)
- `Fwd Header Length.1`: 35 negative values (min: -32212234632.0)
- `min_seg_size_forward`: 35 negative values (min: -536870661.0)
- `Bwd Header Length`: 22 negative values (min: -1073741320.0)
- `Fwd IAT Min`: 17 negative values (min: -12.0)
