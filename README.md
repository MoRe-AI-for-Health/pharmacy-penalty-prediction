# Pharmaceutical Order Penalty Prediction

**MSc Thesis — AI for Health | Stockholm University / DSV**

Predicting B-pack violation penalties in Swedish pharmaceutical wholesale ordering. The model scores each pharmacy order before submission, enabling proactive quantity correction and reducing review workload by up to 93% compared to the deterministic baseline.

---

## Problem

Kronans Apotek (Swedish pharmacy chain) orders pharmaceuticals from Oriola (wholesaler). Oriola enforces a **B-pack rounding rule**: if the pack price (`AIP × BPack`) is below 500 SEK and `OrderedQty mod BPack ≠ 0`, a penalty is charged per order line.

Orders are generated automatically by RELEX (a replenishment system) and submitted daily. RELEX already snaps quantities to B-pack multiples — but it reads B-pack data from the ERP, which syncs weekly. If Oriola updates a B-pack on Tuesday, RELEX uses stale data until the following Monday, creating a 6-day staleness window that causes penalties.

**Goal:** At order time, predict which orders will be penalized so the quantity can be corrected before submission.

---

## Why It Is Hard

| Challenge | Detail |
|-----------|--------|
| Extreme class imbalance | ~0.5% positive rate in typical months (0.14–0.18%); spikes to 0.98% in high-invoicing months |
| Performance ceiling | 76.1% of rule-eligible orders are never penalized by Oriola — genuine label=0 despite meeting the penalty rule. No algorithm can exceed ~0.45–0.55 PR-AUC on current labels |
| Label noise | 28.4% of positive labels are ambiguous: quantity rounding artifacts (`noisy_label=1`, n=7,682) and wholesaler billing quirks (`oriola_bb_mistake=1`, n=532) |
| Temporal shift | Positive rate varies 6× between typical and high-invoicing months; behavioral history features collapse at month boundaries |

---

## Data Pipeline

Three source files feed the pipeline (not included — company data):

| Source | Content |
|--------|---------|
| `labeled_dataset.csv` | Penalized orders from Oriola invoices (label=1) |
| `correct_orders_label0_FIXED.csv` | Correct AG orders (label=0), March BPack bug fixed |
| `oriola_clean.csv` | Weekly pricelist snapshots — BPack and AIP per product per date |

**Key preprocessing decisions:**

- `BB_derived` (recomputed from pricelist) always used over `BB_supplier` (18.3% error rate in supplier-reported column)
- `merge_asof(direction='backward')` for temporal BPack joins — right table sorted by `ListDate` only
- Jan–May 2025 excluded (no label=0 AG files available in that period)
- `ProductID_std` always cast as string: `<6 digits → zfill(6)`, `7 digits → zfill(8)`, `≥9 → None`
- 6,066 label contradiction rows removed (4-field deduplication key)
- March 2026 BPack bug fixed: Swedish locale decimal parsing in AG files produced `BPack=493` instead of correct `BPack=6` — fixed by re-joining to Oriola pricelist

**Temporal train/val/test split** (strict — no future leakage):

| Split | Months | Rows | Positive rate |
|-------|--------|------|---------------|
| Train STD | Jun–Sep 2025 | ~3.3M | — |
| Train EXT | Jun–Dec 2025 + Jan 2026 | ~5.9M | 0.49% |
| Validation | Jan–Feb 2026 | ~1.6M | 0.16% |
| Test (held-out) | Mar 2026 | 618,640 | 0.98% |

---

## Feature Engineering (F16)

16 features derived from pricing and quantity columns. No lag or behavioral history features — they dominated SHAP importance during development but collapsed at month boundaries due to temporal leakage.

**13 base features:**

| Feature | Description |
|---------|-------------|
| `BB_derived` | B-pack eligibility flag: `AIP × BPack < 500` |
| `pack_price` | `AIP × BPack` (SEK) |
| `ratio` | `OrderedQty / BPack` |
| `qty_gap_norm` | `(OrderedQty mod BPack) / BPack` — normalized deviation from nearest multiple |
| `BPack` | Pack size from Oriola pricelist |
| `OrderedQty` | Ordered quantity |
| `order_value` | `AIP × OrderedQty` |
| `bb_rule_flag` | `(pack_price < 500) AND (remainder > 0)` — deterministic rule trigger |
| `log_aip` | Log-transformed unit price |
| `log_bpack` | Log-transformed pack size |
| `log_order_val` | Log-transformed order value |
| `bb_x_gap` | `BB_derived × qty_gap_norm` — interaction term |
| `price_to_threshold` | `(500 − pack_price) / 500` — normalized distance to rule threshold |

**3 historical features:**

| Feature | Description |
|---------|-------------|
| `product_violation_rate` | Rate at which this product has been penalized across all pharmacies |
| `pharm_prod_hist_penalties` | Count of prior penalties for this pharmacy-product pair |
| `upcoming_bpack_signal` | Whether a B-pack change is signaled in the next pricelist entry |

---

## Modelling Approach

Four models trained with Optuna TPE hyperparameter tuning (Train STD → Val):

| Model | Notes |
|-------|-------|
| Logistic Regression | Linear baseline |
| Random Forest | `balanced_subsample` class weighting; resamples per tree |
| XGBoost | `scale_pos_weight`; tuned on 50% of Train STD to reduce wall time |
| LightGBM | `scale_pos_weight`; gradient-based handling of imbalance |

Final models retrained on Train EXT (7 months) using best Optuna params.

**Two label strategies compared:**

- **Approach A (weighted):** All 28,878 label=1 rows kept; noisy rows down-weighted (0.5–0.7)
- **Approach B (clean):** Hard exclusion of all noisy/ambiguous label=1 rows (n=8,214 removed); remaining 20,664 clean positives with uniform weight=1.0

---

## Results

**Primary metric: PR-AUC** — correct for extreme class imbalance. ROC-AUC is inflated by the majority class at 0.5% positive rate.

### Test set (March 2026, held-out)

| Model | Val PR-AUC | Test PR-AUC | R@K=1,000 |
|-------|-----------|-------------|-----------|
| BB Rule (deterministic) | 0.061–0.080 | 0.451 | — |
| Logistic Regression | 0.119/0.104 | 0.401 | 7.6% |
| LightGBM | 0.354/0.322 | 0.384 | 8.4% |
| XGBoost | 0.387/0.423 | 0.479 | 9.4% |
| **Random Forest** | **0.395/0.423** | **0.500** | **12.4%** |

Val PR-AUC shown as Train STD / Train EXT Optuna scores.

### Clean-label retrain (Approach B, hard exclusion)

| Model | Weighted PR-AUC | Clean PR-AUC | Gain |
|-------|----------------|--------------|------|
| LightGBM | 0.384 | 0.565 | +0.181 |
| XGBoost | 0.479 | 0.570 | +0.091 |
| Random Forest | 0.500 | **0.573** | +0.073 |
| Ensemble RF+XGB+LGB | 0.506 | **0.595** | +0.089 |

LGB gains most (+0.181) — gradient boosting is more sensitive to noisy labels than RF's tree-level resampling. The clean-label ensemble (0.595) exceeds the theoretical performance ceiling estimated from the label structure, confirming that the ceiling estimate was itself degraded by noisy training data.

### Per-month stability (Jan–Mar 2026)

| Model | Jan | Feb | Mar | Mean ± Std |
|-------|-----|-----|-----|------------|
| BB Rule | 0.061 | 0.080 | 0.451 | 0.198 ± 0.220 |
| LGB | 0.354 | 0.322 | 0.384 | 0.353 ± 0.031 |
| XGB | 0.387 | 0.423 | 0.479 | 0.430 ± 0.047 |
| RF | 0.395 | 0.423 | 0.500 | 0.439 ± 0.054 |
| Ensemble | 0.395 | 0.418 | 0.506 | 0.440 ± 0.059 |

BB Rule PR-AUC varies widely (std=0.220) driven by Oriola invoicing volume. ML models remain stable (std=0.03–0.06) across months, providing 5–6× lift in typical months (Jan/Feb) and 1.1× in the atypical March period.

---

## Live Deployment Test (April 2026)

The v4 clean RF model was scored against 980,503 live April orders (all Oriola suppliers).

| Model | Matches in invoice | Precision@K=1,000 | Lift vs random |
|-------|-------------------|-------------------|----------------|
| BB Rule | 41 | 4.1% | ~38× |
| XGB | 38 | 3.8% | ~35× |
| **RF (v4\_clean)** | **80** | **8.0%** | **~73×** |

RF top-1,000 flags caught 80 actual penalties from 980,503 orders. Random selection of 1,000 from 980,503 orders (at 1,068 total penalties / 980,503 = 0.109% rate) yields ~1.09 expected — RF achieves **73× lift** over random at K=1,000.

489 penalties were from Kronans own-brand products not present in the Oriola pricelist — structurally uncapturable by any model trained on this data.

---

## Key Findings

1. **Label noise dominates performance.** Hard exclusion of ambiguous label=1 rows is strictly better than soft down-weighting. The 0.3–0.7 weight scheme was insufficient. Future labeling pipelines should validate positive labels before training.

2. **Performance ceiling is label-driven, not model-driven.** 76.1% of BB-rule-eligible orders carry label=0 because Oriola did not invoice them. This is irreducible with current labels — improving labeling coverage is the highest-leverage improvement available.

3. **BB Rule is a poor baseline for typical months.** Its PR-AUC swings from 0.061 to 0.451 depending on Oriola's invoicing volume. ML models maintain consistent ranking quality (std <0.06) regardless of invoicing month.

4. **LGB underperforms RF** despite generally outperforming RF on tabular data. Root cause: RF's `balanced_subsample` independently resamples each tree (stronger imbalance correction than LGB's `scale_pos_weight`), combined with a 6× positive rate shift between validation and test.

5. **B-pack staleness is the dominant driver of penalties.** RELEX uses ERP-sourced B-pack data that syncs weekly from Oriola. Oriola updates daily. The up-to-6-day staleness window causes RELEX to generate non-compliant quantities even when the algorithm is working correctly.

6. **Review volume reduction is the primary operational value.** The deterministic BB Rule flags ~13,000–15,000 orders per month. The RF model at K=5,000 reduces this to 5,000 while retaining 42.8% recall — a 63% reduction in pharmacist review load.

---

## From Model to App

The trained model is also wired into a local decision-support app: a reviewer gives it one week, it scores every order, and surfaces the 100 most worth a human check, with a suggested corrected quantity and a reason tag per order. **It is a local prototype only** — it runs on one machine with no live data connection, has never touched a live order feed, and is not a deployed service. Code: [`app/`](app/) (FastAPI + React). No data or trained model files are included; see [`app/README.md`](app/README.md) for details.

---

## Repository Structure

```
THESIS/
├── penalty_prediction_model.ipynb  # Unified model notebook — complete pipeline
│                                   # Parts 1-10: config, data pipeline, tuning,
│                                   # training, evaluation, SHAP, label noise, figures
├── FinalProcess.ipynb          # Original canonical model notebook (v5, F16)
├── final_data.ipynb            # Data pipeline notebook (load → engineer → split)
├── generate_fig41_final.py     # Standalone script: Figure 4.1 PR curves
├── generate_fig42_shap.py      # Standalone script: Figure 4.2 feature importance
├── retrain_clean_labels_output.txt  # Console output from clean-label retrain run
├── figures/
│   ├── fig41_pr_curves.png          # Thesis Figure 4.1
│   ├── fig42_feature_importance.png # Thesis Figure 4.2
│   ├── shap_bar.png                 # RF SHAP global importance
│   ├── shap_beeswarm.png            # RF SHAP beeswarm
│   ├── shap_local_clear.png         # Local SHAP — true positive (clear case)
│   ├── shap_local_border.png        # Local SHAP — true positive (borderline)
│   ├── shap_local_fn.png            # Local SHAP — false negative
│   ├── fig32_Temporal_Data_Partition.png
│   ├── fig332_bbrule.png
│   └── label composition.png
└── md_files/
    ├── methodology_log.md           # Method decisions and rationale
    ├── results_v4_analysis.md       # Detailed results analysis notes
    └── feedback_coding_standards.md # Coding conventions for this project
```

**Not in repository (company data — confidential):**
- `Kronans_Data/` — all raw order files, pricelist snapshots, and processed datasets
- Trained model files (`*.pkl`)
- Any CSV or Excel output

---

## Dependencies

```
python >= 3.10
pandas, numpy
scikit-learn
xgboost
lightgbm
optuna
shap
matplotlib
joblib
```

---

## Citation

If you use this methodology, please cite the thesis:

> Mohammad Rezaeian. (2026). *Cost-Sensitive Machine Learning for B-Pack Penalty Prediction in Pharmacy Procurement*. MSc Thesis, Department of Computer and Systems Sciences (DSV), Stockholm University.
