# FedGuard — Phase 2 Post-Scaling Collision Audit

Read-only forensic inspection of the cross-split rows removed during Phase 2 post-imputation/scaling deduplication. **No existing training, validation, or test files were modified.**

## 1. Summary

- **Removed from validation**: 64
- **Removed from test**: 87
- **Total removed**: 151 (out of 2,498,037 = **0.00604%**)
- **Same-label pairs**: 151
- **Different-label pairs**: 0

## 2. Exact Root Cause Breakdown

| Cause | Count | Share |
|---|---:|---:|
| `collapsed_by_float32_rounding_after_scaling` | 151 | 100.00% |

## 3. Label Pair Breakdown

| Removed vs Matched Label | Count |
|---|---:|
| `BENIGN vs BENIGN` | 119 |
| `DoS vs DoS` | 32 |

## 5. Features Involved in `float32` Rounding Collapses

- Max `|diff|` in scaled `float64`: `2.264e-07`
- Median `|diff|` in scaled `float64`: `0.0`

- `Fwd Packets/s`: 90
- `Flow Packets/s`: 88
- `Flow IAT Std`: 44
- `Fwd IAT Std`: 40
- `Flow Bytes/s`: 39
- `Flow Duration`: 7
- `Bwd Packets/s`: 4

## 6. Impact Assessment

- The removed rows represent **~0.006%** of the deduplicated dataset (`val` and `test` only; `X_train` was never altered).
- Removing these colliding pairs ensures **strict zero overlap** in the actual `float32` model input space across `train`, `val`, and `test`, preventing any exact duplicate from inflating validation/test metrics.
- Class proportions across all seven classes (especially minority classes `BruteForce`, `WebAttack`, and `Bot`) were practically unaffected (check label pair table above).
- **Recommendation**: Keep the existing Phase 2 dataset unchanged.
