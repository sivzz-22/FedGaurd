# FedGuard — Phase 4 Training & Evaluation Report (`dev_100k` Baseline)

> **Scope Note**: Trained on the balanced-minority **`dev_100k` development subset only** using unweighted `CrossEntropyLoss`. These metrics validate the 1D CNN pipeline and are **not** final full-dataset performance claims.

## 1. Run Summary

- **Device**: `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU)
- **Dataset**: `dev_100k` (train=69,999, val=15,000, test=15,000)
- **Batch size**: `32` | **Optimizer**: `adamw` (lr=`0.001`, wd=`0.0001`)
- **Epochs completed**: `8` / `15` | **Best epoch**: `4` (monitored: `macro_f1`)
- **Training runtime**: `104.59 s`
- **Parameters**: `35,751` (FE: `35,296`, Head: `455`)
- **Checkpoint**: `models/phase4_cnn1d_dev100k_best.pt` (`153.27 KiB`)
- **Reload consistency max |diff|**: `0.00e+00`

## 2. Overall Metrics (Best Validation Checkpoint)

| Split | Loss | Accuracy | Precision (Macro) | Recall (Macro) | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Validation (`dev_100k`)** | 0.0661 | 0.9748 | 0.9184 | 0.9175 | 0.9098 | 0.9748 |
| Held-out Test (`dev_100k`, single pass) | 0.0650 | 0.9749 | 0.9187 | 0.9201 | 0.9116 | 0.9750 |

## 3. Per-Class Metrics (Validation Set)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `BENIGN` | 0.9860 | 0.9830 | 0.9845 | 12,129 |
| `DDoS` | 0.9854 | 0.9854 | 0.9854 | 753 |
| `DoS` | 0.9658 | 0.9445 | 0.9551 | 1,136 |
| `PortScan` | 0.8342 | 0.9361 | 0.8822 | 532 |
| `BruteForce` | 0.9481 | 0.9733 | 0.9605 | 150 |
| `WebAttack` | 0.7513 | 0.9867 | 0.8530 | 150 |
| `Bot` | 0.9583 | 0.6133 | 0.7480 | 150 |

### Minority / Harder Classes Observation

- `Bot` (support=150): F1=`0.7480`, Recall=`0.6133`

## 4. Confusion Matrix (Validation Set)

| True \ Pred | BENIGN | DDoS | DoS | PortScan | BruteForce | WebAttack | Bot |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BENIGN`** | 11923 | 10 | 37 | 99 | 8 | 48 | 4 |
| **`DDoS`** | 10 | 742 | 1 | 0 | 0 | 0 | 0 |
| **`DoS`** | 63 | 0 | 1073 | 0 | 0 | 0 | 0 |
| **`PortScan`** | 33 | 1 | 0 | 498 | 0 | 0 | 0 |
| **`BruteForce`** | 3 | 0 | 0 | 0 | 146 | 1 | 0 |
| **`WebAttack`** | 2 | 0 | 0 | 0 | 0 | 148 | 0 |
| **`Bot`** | 58 | 0 | 0 | 0 | 0 | 0 | 92 |

## 5. Hardware & Memory Usage

- **Peak process RSS**: `1438.05 MiB`
- **System RAM total / available**: `7.34 GiB` / `1.14 GiB`
- **GPU VRAM total / free (before)**: `4095.50 MiB` / `3305.70 MiB`
- **GPU peak allocated / reserved**: `22.80 MiB` / `44.00 MiB`

## 6. Generated Figures

- `reports/figures/phase4_loss_curve_dev100k.png`
- `reports/figures/phase4_accuracy_curve_dev100k.png`
- `reports/figures/phase4_confusion_matrix_dev100k.png`
