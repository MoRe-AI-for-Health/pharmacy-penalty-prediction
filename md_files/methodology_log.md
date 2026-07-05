# Methodology — Penalty Prediction Model
## Kronans Apotek / Oriola · Swedish Pharmaceutical Procurement

---

## 1. Problem Definition

Predict penalty probability per pharmacy order at order time. Enables RELEX to adjust quantities before release.

**BB rule:** `AIP × BPack < 500 SEK` AND `OrderedQty mod BPack ≠ 0`  
**Egenvård rule (undocumented):** `AIP × OrderedQty < 500 SEK` AND `OrderedQty mod BPack ≠ 0`

**Metric: PR-AUC** — positive rate ~0.54%, random baseline ≈ 0.0054. ROC-AUC inflated by majority class.

---

## 2. Data Sources

| File | Rows | Content |
|---|---|---|
| `labeled_dataset.csv` | 63,995 | Label=1 — penalty invoice rows |
| `correct_orders_label0_FIXED.csv` | 7,479,121 | Label=0 — correct AG orders (March BPack + NaN bugs fixed) |
| `oriola_clean.csv` | ~874K | Oriola pricelist (BPack, AIP per product per date) |

**Data gaps:** Jan–May 2025 AG order files missing → exclude those months from training. Jan 2026 invoice missing → excluded.

---

## 3. Preprocessing

**Phase 1:** ProductID standardised to 7-digit zero-padded string. Merged with pricelist via `merge_asof`. Derived: `pack_price`, `ratio`, `remainder`, `BB_derived`, `is_multiple`. Excluded `Netto` (leakage) and `UpcomingBPack` (future state).

**Phase 2 — Sample weights:**

| Group | Condition | Weight |
|---|---|---|
| Clean | Clear BB violation | 1.0 |
| Group B | BB_supplier ≠ BB_derived | 0.6 |
| Group C | Confirmed Oriola billing error | 0.3 |
| Noisy | `noisy_label == 1` | 0.3 |

**Two critical bugs fixed (2026-04-22/23):**
- March 2026 NaN labels: `correct_orders_label0.csv` had NaN for 612,585 March rows → silently dropped by `dropna()`. Fix: `l0['label'] = 0`.
- March 2026 BPack wrong: March rows never joined to Oriola pricelist (BPack median 493 vs correct 6) → BB rule fired on 626k normal orders (FP rate 14.4%). Fix: `fix_march_bpack.py` → `correct_orders_label0_FIXED.csv`.

---

## 4. Feature Engineering

**Final 18 features (Second Approach):**
```
BB_derived, is_multiple, ratio, remainder, qty_gap_norm, AIP, BPack,
pack_price, OrderedQty, order_value, bb_rule_flag, order_val_flag,
either_flag, log_aip, log_bpack, log_qty, log_order_val, ratio_clipped
```
`bb_rule_flag = (pack_price < 500) & (remainder > 0)`  
`order_value = AIP × OrderedQty` (Egenvård threshold)

**Abandoned:** Behavioural history features (pharmacy/product penalty counts) — dominated SHAP (0.917 contribution) but collapsed at month boundaries. Lag features → same problem.

---

## 5. Train / Validation / Test Split

Random and full-history splits abandoned (leakage, Jan–May artifact).

**Final temporal split:**
- Train: Jun–Sep 2025 (+Nov–Dec for extended)
- Val: Oct 2025 (Nov–Dec anomalous — only 0.11% pos rate)
- Test: Feb–Mar 2026 | 1,383,597 rows | pos_rate = 0.54%

Jan–May 2025 excluded (no label=0). Jan 2026 excluded (no label=1).

---

## 6. Final Model Results (both bugs fixed)

| Rank | Approach | Train | PR-AUC | Lift |
|------|----------|-------|--------|------|
| **1** | **RF** | **Jun–Sep+Nov–Dec** | **0.5731** | **×106** |
| 2 | Stacking RF→LR | Jun–Sep+Nov–Dec | 0.5680 | ×105 |
| 3 | Soft-vote RF+XGB | Jun–Sep+Nov–Dec | 0.5593 | ×104 |
| 4 | Soft-vote RF+XGB | Jun–Sep | 0.5559 | ×103 |
| 5 | Stacking RF→LR | Jun–Sep | 0.5508 | ×102 |
| 6 | RF | Jun–Sep | 0.5405 | ×100 |
| — | Hard BB rule | — | 0.3397 | ×63 |
| — | Random baseline | — | 0.0054 | ×1 |

Individual models (extended, 4models script): RF=0.5425 | XGB=0.3975 | LGB=0.1511 | LR=0.3057

---

## 7. SHAP Analysis — RF (18 features)

| Feature | Mean |SHAP| | Share |
|---------|------------|-------|
| bb_rule_flag | 0.1273 | **22.9%** |
| pack_price | 0.0513 | 9.2% |
| either_flag | 0.0506 | 9.1% |
| is_multiple | 0.0437 | 7.9% |
| log_aip / AIP | ~0.038 | 6.8% each |

**FNs missed:** price features push toward normal — AIP=−0.069, pack_price=−0.060. Model: "rule fires but this is cheap — probably fine."

**Note:** 22.9% is the correct SHAP value. Previous "77%" was XGB gain-based importance (biased metric).

---

## 8. Error Analysis — RF Extended (threshold 0.746)

TP=4,903 | FP=4,893 | FN=2,528 | TN=1,371,273 | P=50.1% | R=66.0%

| BPack range | FN_rate |
|------------|---------|
| 1–5 | 46.4% |
| 6–20 | 31.9% |
| 21–50 | 39.8% |
| **51–100** | **100%** — blind spot |

- Pharmacy 10901: 387 FPs, 0 positives — fires rule but never penalised
- Product 46459: all top-10 FPs (score=0.998) — labeling conflict (anomalous Apr 2025, normal Jun 2025+)

---

## 9. Key Findings

1. **Complete months only** — 9 months beat all-years incomplete data. Jan–May 2025 exclusion critical.
2. **Behavioural history = temporal leakage** — resets at month boundaries, collapses on test.
3. **bb_rule_flag is the top feature** (22.9% SHAP) when correctly computed.
4. **Extended training helps** (+0.033) once BPack bug fixed. Previous "it hurts" was a bug artifact.
5. **Egenvård rule undocumented** — 2,659 rows · 49,192 SEK penalised by `AIP × OrderedQty < 500` instead of BB rule.
6. **BPack=1 mathematically impossible** — 6,919 rows · 128,002 SEK penalised using wrong BPack.

---

## 10. Dispute Work

**BPack=1:** `BPack1_Patrik_Dispute_Final.xlsx` — 6,919 rows · 128,002 SEK · 20 own-brand products.  
**Mystery Penalties:** `Mystery_Penalties_Dispute.xlsx` — 2,659 rows · 49,192 SEK (Egenvård rule not BB rule).

---

## 11. File Index

| File | Path | Purpose |
|---|---|---|
| `second_approach.ipynb` | `S:\THESIS\` | Final model notebook |
| `preprocessing.ipynb` | `S:\THESIS\Kronans_Data\` | Preprocessing pipeline |
| `correct_orders_label0_FIXED.csv` | `...\0Clean_DATA\` | Label=0 master (use this, not original) |
| `labeled_dataset.csv` | `...\0Clean_DATA\` | Label=1 master |
| `run_4models_analysis.py` | `S:\tmp\` | 4-model comparison script |
| `run_stacking.py` | `S:\tmp\` | Stacking + ensemble script |
| `run_shap_analysis.py` | `S:\tmp\` | SHAP analysis script |
| `fix_march_bpack.py` | `S:\tmp\` | Generates FIXED label=0 file |
| `BPack1_Patrik_Dispute_Final.xlsx` | `...\results\` | BPack=1 dispute |
| `Mystery_Penalties_Dispute.xlsx` | `...\results\` | Egenvård mystery dispute |

---
*Last updated: 2026-04-23*
