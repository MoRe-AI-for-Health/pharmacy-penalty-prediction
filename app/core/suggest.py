"""
The second agent's core duty: given an order's current quantity and the
CURRENT pack size (from lookups.py, not the pack size at training time),
work out (a) whether the order currently breaks the BB rule, and (b) what
quantity would fix it.

Deliberately plain arithmetic, not a model and not an LLM call. The point
of this file is that the suggested number is right every time, not just
probably right. See project_penalty_review_copilot.md, "Stage 3:
Enrichment", for why this is a fixed calculation on purpose.
"""
import math

import pandas as pd


def _is_missing(x):
    return x is None or pd.isna(x)


def bb_rule_status(ordered_qty, bpack, pack_price, price_threshold=500):
    """Pass/Fail, same logic as bb_rule_flag in features.py, but evaluated
    against the CURRENT bpack from this week's price list, not the bpack
    recorded at order time. This is exactly the check that catches a
    RELEX-Gap case: the order used an old pack size that's since changed.
    """
    if _is_missing(bpack) or bpack <= 0:
        return "UNKNOWN"
    remainder = ordered_qty % bpack
    in_bb_zone = not _is_missing(pack_price) and pack_price < price_threshold
    is_multiple = remainder == 0
    if in_bb_zone and not is_multiple:
        return "FAIL"
    return "PASS"


def suggested_order_qty(ordered_qty, bpack, direction="nearest"):
    """Round the ordered quantity to the nearest valid multiple of the
    current pack size. `direction`: "nearest" (default), "up", or "down".
    Returns None if there's no current pack size to check against (e.g.
    product missing from this week's price list, flag to a human rather
    than guess).
    """
    if _is_missing(bpack) or bpack <= 0:
        return None
    packs = ordered_qty / bpack
    if direction == "up":
        n_packs = max(1, math.ceil(packs))
    elif direction == "down":
        n_packs = max(1, math.floor(packs))
    else:
        n_packs = max(1, round(packs))
    return int(n_packs * bpack)


# The REAL penalty fee, verified 2026-08-25 against the real "Netto"
# column across ALL 65,131 real penalized order lines in the historical
# data (labeled_dataset.csv): exactly 18.50 SEK, zero variation, every
# single row, across all 15 months on record. A flat per-line admin fee,
# NOT proportional to product price, order size, or quantity gap. Replaces
# an earlier proxy (quantity-difference x unit price) that measured order
# value, not the real penalty, and could show numbers in the thousands of
# SEK for a fee that's actually always 18.50.
REAL_PENALTY_FEE_SEK = 18.50


def real_penalty_sek(bb_status_now):
    """The real SEK amount at stake if this order is left unfixed: the
    flat per-line fee, only when there's an actual violation right now
    (bb_status_now == "FAIL"). None otherwise, nothing to prevent if the
    order isn't actually breaking the rule.
    """
    return REAL_PENALTY_FEE_SEK if bb_status_now == "FAIL" else None
