---
name: Coding and Working Standards
description: Enforced rules — apply automatically
type: feedback
originSessionId: b5c3aef3-be89-4c39-95b9-727b2076e1c8
---
## ProductID_std — absolute rules
- Always **string**, never float. Load: `dtype={'ProductID_std': str}`
- Standardize: <6→zfill(6) | 6→keep | 7→zfill(8) | 8→keep | ≥9→None
- Leading zeros are meaningful. No `.0` artifacts.

## BB rules
- `BB_derived` = ground truth. Never `BB_supplier` (18.3% error rate).
- BB=1 (Ja) → enforced → penalty risk | BB=0 (Nej) → free → no penalty
- Compute: `BB_derived = (AIP × BPack < 500).astype(float)` (handle NaN explicitly)
- `Netto` column: NEVER use (18/185 decimal-comma artifact, leaks labels)

## Data file
Always use `correct_orders_label0_FIXED.csv`. Never the original (March bugs).

## Model framing
- Predict **penalty probability** (label=1). Never "compliance probability."
- noisy_label check: `== 1` (values are 0 and 1, not floats like 0.3)

## Working discipline
- Run when next step is obvious. Only ask when a real decision is needed.
- Modify only sections explicitly requested.
- `merge_asof` right table: sort by date only (not by ProductID first).

## Excel outputs
Freeze panes A2 | Auto-filter | Header: dark blue #1F3864 white bold | Save to `data_clean/`
