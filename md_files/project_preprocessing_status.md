---
name: Preprocessing Architecture
description: Pipeline, canonical files, key decisions — DATA COMPLETE
type: project
---
## Canonical Files (0Clean_DATA/)
| File | Rows | Notes |
|------|------|-------|
| oriola_clean.csv | 874,224 | Sort by ListDate only (merge_asof requirement) |
| labeled_dataset.csv | 65,131 | All label=1, Jun 2025 – Mar 2026 |
| correct_orders_label0_FIXED.csv | 8,091,560 | USE THIS ONLY — March BPack corrected, labels fixed |

Never use `correct_orders_label0.csv`.

## Key Decisions
- BB_derived always over BB_supplier (18.3% error rate in BB_supplier)
- merge_asof(direction='backward') for temporal BPack joins — right table sorted by ListDate only
- Jan–May 2025 excluded from training (no label=0 AG files available)
- ProductID_std: always string dtype, <6→zfill(6), 7→zfill(8), ≥9→None
- Label contradictions: 6,066 rows removed (4-field key: PharmacyID + ProductID_std + OrderDate + OrderedQty)

## labeled_dataset.csv — Anomaly Groups (v4 thesis)
| Type | Flag | Count | Approach A weight |
|------|------|-------|------------------|
| Clean | — | 20,664 | 1.0 |
| Type 2 (pack price error) | oriola_bb_mistake=1 | 532 | 0.7 |
| Type 1 (qty multiple error) | noisy_label=1 | 7,682 | 0.5 |
| Approach B excluded | both types | 8,214 | removed |

## correct_orders_label0 At-Risk Sub-groups
| Sub-group | Rows | Weight |
|-----------|------|--------|
| Safe + SG3 | majority | 1.0 |
| SG2 (product risky elsewhere) | 33,007 | 0.7 |
| SG1 (same pair penalized) | 24,709 | 0.5 |

## March 2026 BPack Fix
Original file had BPack median=493 (wrong) vs 6 (correct from pricelist).
Fix: fix_march_bpack.py re-joins to Oriola, recomputes pack_price/ratio/remainder/BB_derived.
Output: correct_orders_label0_FIXED.csv — always use this.
