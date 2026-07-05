---
name: Verified Numbers — Do Not Re-check
description: Verified counts, 3 data bugs fixed, v4 performance results confirmed.
type: project
---
## Verified Correct (v4 canonical)
| Claim | Value |
|-------|-------|
| labeled_dataset rows | 65,131 |
| label=0 rows (FIXED file) | 8,091,560 |
| noisy_label=1 (Type 1) | 7,682 |
| oriola_bb_mistake=1 (Type 2) | 532 |
| Both flags overlap | 0 |
| Clean positives | 20,664 |
| Hard excluded (Approach B) | 8,214 |
| oriola_clean rows | 874,224 |
| BB_supplier error rate | 18.3% |
| Penalty amount | 18.5 SEK excl. VAT |

## Rule Zone (verified)
| Claim | Value |
|-------|-------|
| Total orders | 8,156,691 |
| Rule zone (pack_price<500 AND qty not BPack multiple) | 207,903 (2.55%) |
| Rule zone penalized | 49,592 (23.9%) |
| Rule zone NOT penalized | 158,311 (76.1% → performance ceiling) |
| Penalties without rule trigger | 15,539 (23.9% of label=1) |
| Penalties with BPack=1 (impossible under rule) | 9,756 (15.0% of label=1) |

## Three Data Bugs Fixed
| Bug | Root cause | Fix |
|-----|-----------|-----|
| March 2026 BPack wrong (median 493 vs 6) | Swedish locale decimal parsing in AG files | fix_march_bpack.py → FIXED file |
| BB_derived stale after BPack fix | Column not recomputed | Recompute at load time |
| Oct 2025 val inside train EXT window | Train EXT includes Nov+Dec after Oct | Moved val to Jan–Feb 2026 |

## Performance (v4 — March 2026 test set)
| Model | Test PR-AUC | R@K=1,000 |
|-------|------------|-----------|
| RF | 0.500 | 12.4% (749 caught) |
| XGB | 0.479 | 9.4% |
| LGB | 0.384 | 8.4% |
| LR | 0.401 | 7.6% |
| BB Rule | 0.451 | — |

April live invoice (v4_clean): RF 80/1K (8%), ~73x lift. LGB/LR collapsed with all-supplier scope.

## Performance Ceiling
~0.45–0.55 PR-AUC structural limit: 76.1% of BB rule violations carry label=0 (wholesaler never invoiced them). Not a model weakness — irreducible from current label definition.
