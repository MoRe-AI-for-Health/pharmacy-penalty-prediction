---
name: Model Training — Final Results
description: v4 FINAL canonical thesis results. RF=0.500 best test PR-AUC. F16 features.
type: project
---
## Canonical Version: v4 (F16 features, thesis numbers)

**Models saved:** `s:\THESIS\Kronans_Data\results\models_v4\` — v4_rf.pkl, v4_xgb.pkl, v4_lgb.pkl, v4_lr.pkl

### Data Split
| Partition | Months | Rows | Pos rate |
|-----------|--------|------|----------|
| Train STD | Jun–Sep 2025 | 3,280,868 | — (Optuna tuning) |
| Train EXT | Jun–Dec 2025 | 5,906,587 | 0.49% |
| Validation | Jan–Feb 2026 | 1,603,778 | 0.16% |
| Test (held-out) | Mar 2026 | 618,640 | 0.98% |

### F16 Feature Set (thesis canonical)
13 base features + 3 historical:
- Base: BB_derived, ratio, qty_gap_norm, BPack, pack_price, OrderedQty, order_value, bb_rule_flag, log_aip, log_bpack, log_order_val, bb_x_gap, price_to_threshold
- Historical: product_violation_rate, pharm_prod_hist_penalties, upcoming_bpack_signal
- Code variable name: F15 (legacy naming, 16 actual features)

### Test Results (March 2026 — thesis Table 4.1)
| Model | Val PR-AUC | Test PR-AUC | R@K=1,000 |
|-------|-----------|------------|-----------|
| BB Rule | 0.061/0.080 | 0.451 | — |
| LR | 0.119/0.104 | 0.401 | 7.6% |
| LGB | 0.354/0.322 | 0.384 | 8.4% |
| XGB | 0.387/0.423 | **0.479** | 9.4% |
| RF | 0.395/0.423 | **0.500** | 12.4% |

RF best. At K=1,000: catches 749 of 6,055 March penalties (~166,000 SEK/year savings).

### Clean-Label Retrain (Approach B, thesis Table 4.7)
| Model | Test weighted | Test clean | Delta |
|-------|--------------|------------|-------|
| RF | 0.4997 | 0.5725 | +0.073 |
| XGB | 0.4793 | 0.5701 | +0.091 |
| LGB | 0.3837 | 0.5646 | +0.181 |

### Label Noise (Approach A — Weighted Training)
| Type | Flag | Count | Weight |
|------|------|-------|--------|
| Clean positives | — | 20,664 | 1.0 |
| Type 1 (qty multiple error) | noisy_label=1 | 7,682 | 0.5 |
| Type 2 (pack price error) | oriola_bb_mistake=1 | 532 | 0.7 |
| Approach B hard excluded | both types | 8,214 | removed |

### Performance Ceiling
~0.45–0.55 PR-AUC. Structural limit: 76.1% of BB rule violations are never invoiced by the wholesaler → label=0 despite being genuine violations. No algorithm can exceed this on current labels.

### v5 Note
v5 models exist (F16, noisy-label only, no clean retrain) but give worse results — v5 April re-score added to §4.9 of practical.md. v4_clean remains canonical for the thesis.

### History (do not use in thesis)
v3c ensemble = 0.4520 (F13, Feb+Mar test, wrong split) — DISCARDED.
v3b RF = 0.4489 — DISCARDED. All v3x numbers are superseded by v4.
