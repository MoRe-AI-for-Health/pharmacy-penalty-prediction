---
name: Label=0 Dataset Reference
description: Key facts for correct_orders_label0_FIXED.csv — loading rules, columns, sub-groups
type: project
originSessionId: b5c3aef3-be89-4c39-95b9-727b2076e1c8
---
## Always Use FIXED Version
`correct_orders_label0_FIXED.csv` — 7,479,121 × 15 cols  
Original `correct_orders_label0.csv` has March 2026 bugs (NaN labels + wrong BPack).

## Columns
OrderDate, month, PharmacyID, PharmacyName, ProductID_std, ProductName, SupplierName,
OrderedQty, AIP, BPack, pack_price, BB_derived, is_multiple, label, pricelist_matched

## Loading
```python
pd.read_csv(path, dtype={'ProductID_std': str}, low_memory=False)
# label column is already 0 for all rows including March 2026
```

## At-Risk Sub-groups (BB=1 AND is_multiple=0)
| Sub-group | Rows | Weight |
|-----------|------|--------|
| SG1 — same pharmacy+product penalized before | 24,709 | 0.5 |
| SG2 — product penalized at other pharmacies | 33,007 | 0.7 |
| SG3 — product never penalized anywhere | 93,375 | 1.0 |
| Total at-risk | 151,091 (2.02%) | |

## Date Range
Jun 2025 – Mar 2026 | Jan–May 2025 absent (no AG files) | Jan 2026 absent (no label=1)
