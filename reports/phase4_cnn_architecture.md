# FedGuard — Phase 4 Lightweight 1D CNN Architecture

## 1. Architecture Summary

- **Model class**: `FedGuardCNN1D` (`src/models/cnn1d.py`)
- **Input**: `69` preprocessed numerical features → reshaped to `[B, 1, 69]`
- **Conv channels**: `[32, 64, 64]` (`kernel_size=3`, `padding=1`, `bias=False` before BatchNorm)
- **Adaptive pooling**: `AdaptiveAvgPool1d(output_size=4)`
- **Projection layer**: `Linear(256, 64) → ReLU → Dropout(0.2)`
- **Separate classification head**: `classifier = Linear(64, 7)` → raw 7-class logits `[B, 7]`

### Layer-by-Layer Tensor Shapes

| Stage | Layer | Output Shape |
|---|---|---|
| Input | Flow vector | `[B, 69]` |
| Reshape | `unsqueeze(1)` | `[B, 1, 69]` |
| Block 1 | `Conv1d(1→32, k=3, p=1) + BN + ReLU + MaxPool1d(2)` | `[B, 32, 34]` |
| Block 2 | `Conv1d(32→64, k=3, p=1) + BN + ReLU + MaxPool1d(2)` | `[B, 64, 17]` |
| Block 3 | `Conv1d(64→64, k=3, p=1) + BN + ReLU + AdaptiveAvgPool1d(4)` | `[B, 64, 4]` |
| Embed | `Flatten + Linear(→64) + ReLU + Dropout(0.2)` | `[B, 64]` |
| Head | `classifier = Linear(64→7)` | `[B, 7]` |

## 2. Parameter Count & Checkpoint Footprint

- **Total parameters**: `35,751`
- **Trainable parameters**: `35,751`
- **Shared feature extractor**: `35,296`
- **Separate classifier head**: `455`
- **Checkpoint file size**: `153.27 KiB`

## 3. Why 1D CNN for Tabular Network-Flow Features?

In CICIDS2017 (`MachineLearningCSV`), related statistical flow descriptors are grouped consecutively in the column order (e.g., forward/backward packet length stats `Max/Min/Mean/Std`, flow/fwd/bwd inter-arrival times `Total/Mean/Std/Max/Min`, TCP flag counts, bulk/subflow metrics, and active/idle durations). Applying `Conv1d` with `kernel_size=3` lets the network extract local cross-feature patterns within these correlated groups using far fewer parameters and lower VRAM/communication cost than a wide MLP.

> **Caveat**: Tabular feature order is not a true physical 1D signal across *distant* column groups; convolutions only capture local adjacency. The shared feature extractor + isolated linear head keeps the model compact and ready for later parameter-level experiments.

## 4. Exact Class Ordering

`0: BENIGN`, `1: DDoS`, `2: DoS`, `3: PortScan`, `4: BruteForce`, `5: WebAttack`, `6: Bot`

## 5. Exact Input Feature Order (69 Features)

| Index | Feature Name |
|---:|---|
| 0 | `Destination Port` |
| 1 | `Flow Duration` |
| 2 | `Total Fwd Packets` |
| 3 | `Total Backward Packets` |
| 4 | `Total Length of Fwd Packets` |
| 5 | `Total Length of Bwd Packets` |
| 6 | `Fwd Packet Length Max` |
| 7 | `Fwd Packet Length Min` |
| 8 | `Fwd Packet Length Mean` |
| 9 | `Fwd Packet Length Std` |
| 10 | `Bwd Packet Length Max` |
| 11 | `Bwd Packet Length Min` |
| 12 | `Bwd Packet Length Mean` |
| 13 | `Bwd Packet Length Std` |
| 14 | `Flow Bytes/s` |
| 15 | `Flow Packets/s` |
| 16 | `Flow IAT Mean` |
| 17 | `Flow IAT Std` |
| 18 | `Flow IAT Max` |
| 19 | `Flow IAT Min` |
| 20 | `Fwd IAT Total` |
| 21 | `Fwd IAT Mean` |
| 22 | `Fwd IAT Std` |
| 23 | `Fwd IAT Max` |
| 24 | `Fwd IAT Min` |
| 25 | `Bwd IAT Total` |
| 26 | `Bwd IAT Mean` |
| 27 | `Bwd IAT Std` |
| 28 | `Bwd IAT Max` |
| 29 | `Bwd IAT Min` |
| 30 | `Fwd PSH Flags` |
| 31 | `Fwd URG Flags` |
| 32 | `Fwd Header Length` |
| 33 | `Bwd Header Length` |
| 34 | `Fwd Packets/s` |
| 35 | `Bwd Packets/s` |
| 36 | `Min Packet Length` |
| 37 | `Max Packet Length` |
| 38 | `Packet Length Mean` |
| 39 | `Packet Length Std` |
| 40 | `Packet Length Variance` |
| 41 | `FIN Flag Count` |
| 42 | `SYN Flag Count` |
| 43 | `RST Flag Count` |
| 44 | `PSH Flag Count` |
| 45 | `ACK Flag Count` |
| 46 | `URG Flag Count` |
| 47 | `CWE Flag Count` |
| 48 | `ECE Flag Count` |
| 49 | `Down/Up Ratio` |
| 50 | `Average Packet Size` |
| 51 | `Avg Fwd Segment Size` |
| 52 | `Avg Bwd Segment Size` |
| 53 | `Subflow Fwd Packets` |
| 54 | `Subflow Fwd Bytes` |
| 55 | `Subflow Bwd Packets` |
| 56 | `Subflow Bwd Bytes` |
| 57 | `Init_Win_bytes_forward` |
| 58 | `Init_Win_bytes_backward` |
| 59 | `act_data_pkt_fwd` |
| 60 | `min_seg_size_forward` |
| 61 | `Active Mean` |
| 62 | `Active Std` |
| 63 | `Active Max` |
| 64 | `Active Min` |
| 65 | `Idle Mean` |
| 66 | `Idle Std` |
| 67 | `Idle Max` |
| 68 | `Idle Min` |
