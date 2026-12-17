"""
Stage 2 of the pipeline: picks the top N orders to review, and tags each
flagged product with a root cause. Rules only, exact math on real history,
not the model, not RAG, not a language model's judgment. See
project_penalty_review_copilot.md, "Stage 2: Prioritization".

Every rule here is grounded in a real root-cause investigation and
validated against 5 labeled real examples before being trusted:
  a chronic repeat-offender product -> Chronic Ordering
  three seasonal products            -> Seasonal Spike
  one product whose price moved out of the rule's scope -> Exited Zone
(Product identities and the matching unit test are kept out of this
public copy; see the app README.)
"""
import pandas as pd


def has_exited_zone(product_id, pricelist_df, product_name=None, id_col="ProductID_std",
                     name_col="ProductName", price_threshold=500):
    """True if this product's pack price has crossed from below the
    BB-rule threshold to at or above it, and stayed there.

    Verified against a real case: one product's pack size jumped sharply
    (a multi-fold increase) on a specific date, pushing its pack price
    from well under the 500 SEK threshold to well above it. Real
    violations for this product stopped completely right after that
    date, matching the theory exactly.

    MUST be given product_name, or this silently breaks: found by testing
    against the labeled real examples, not a hypothetical. Same root
    cause as lookups.py's identity_uncertain fix: the supplier ran a
    mass update that reassigned a batch of ProductID_std codes on a
    single date, each one now pointing at an unrelated product. Without
    the product_name filter, "the latest price for this ID" is
    frequently some other product entirely, and this function returns
    confidently wrong answers, it did on most of the real test cases
    before this fix.
    """
    hist = pricelist_df[pricelist_df[id_col] == product_id].sort_values("ListDate")
    if product_name is not None and name_col in hist.columns:
        own_name = str(product_name).strip().upper()
        hist = hist[hist[name_col].astype(str).str.strip().str.upper() == own_name]
    if hist.empty:
        return False
    pack_price = hist["AIP"] * hist["BPack"]
    was_in_zone = bool((pack_price < price_threshold).any())
    currently_out = bool(pack_price.iloc[-1] >= price_threshold)
    return was_in_zone and currently_out


def classify_root_cause(product_id, pricelist_df, monthly_violations,
                         bb_rule_currently_failing, all_months, product_name=None,
                         chronic_ratio_threshold=0.3, id_col="ProductID_std"):
    """Returns one of: "Exited Zone", "Chronic Ordering", "Seasonal Spike",
    "RELEX Gap", "Other".

    monthly_violations: a pandas Series of violation counts for this
    product, indexed by month string ('2025-06', ...). May be SPARSE
    (e.g. straight from a groupby, only months with at least 1 violation
    present), this function reindexes it against `all_months` and fills
    the gaps with 0 itself, don't pre-fill it yourself.

    all_months: the full sorted list of calendar months covered by the
    whole dataset (not just this product), e.g. ['2025-01', ..., '2026-03'].
    REQUIRED, not optional: found by testing that using a sparse,
    months-with-violations-only series breaks the recency check. Real
    example: one product had violations for several months in a row,
    then one last isolated blip months later, nothing after. A sparse
    series' "last 3 entries" would skip straight over the dead months
    and land back on the earlier active period, making a long-dead
    product look active. Reindexed against the full calendar range, the
    last 3 REAL months correctly show almost nothing, and it classifies
    as Seasonal like it should.

    chronic_ratio_threshold=0.3: if the product's average violations per
    month over its LAST 3 calendar months is still at least 30% of its
    all-time monthly average, it's still persistently active (Chronic).
    Below that, it's tapered off from a past peak (Seasonal). Validated
    against the known labeled real examples: the true chronic case
    scored well above this threshold, every true seasonal case scored
    far below it once correctly reindexed, a huge margin, not a
    fine-tuned guess.
    """
    if has_exited_zone(product_id, pricelist_df, product_name=product_name, id_col=id_col):
        return "Exited Zone"

    if monthly_violations is None or len(monthly_violations) == 0 or monthly_violations.sum() == 0:
        return "RELEX Gap" if bb_rule_currently_failing else "Other"

    mv = monthly_violations.reindex(all_months, fill_value=0).sort_index()
    overall_avg = mv.mean()
    recent_avg = mv.tail(3).mean()
    if overall_avg == 0:
        return "RELEX Gap" if bb_rule_currently_failing else "Other"

    ratio = recent_avg / overall_avg
    if ratio >= chronic_ratio_threshold:
        return "Chronic Ordering"
    return "Seasonal Spike"


def select_top_n(orders_df, violation_count_col="times_penalized", risk_col="risk_pct",
                  n=100, chronic_override_n=20, product_col="ProductID_std"):
    """Two explainable tiers, not one blended score, see
    project_penalty_review_copilot.md "Stage 2" for why.

    Tier 1 (chronic override): the `chronic_override_n` DISTINCT products
    with the highest historical violation count get one representative
    order each (their highest-risk order this week), included regardless
    of this run's model score, so a known repeat offender never slips
    through a quiet week.
    Tier 2 (risk-ranked fill): the remaining slots filled by risk_pct,
    highest first, across all remaining orders.

    Adds a `selection_reason` column ("chronic_override" or "risk_score")
    and a `rank` column, chronic-override rows ranked first.

    FIXED, found by looking at the real running app, not a hypothetical:
    this used to just take the top `chronic_override_n` ORDER ROWS sorted
    by violation count. Since violation count is a per-product number, if
    one popular product had many orders that week, all of them tied for
    the highest count and flooded the entire override tier with 20
    copies of the SAME product, crowding out every other real repeat
    offender. Now it picks distinct products first, then one order per
    product.
    """
    distinct_products = orders_df.drop_duplicates(product_col)[[product_col, violation_count_col]]
    top_products = (
        distinct_products.sort_values(violation_count_col, ascending=False)
        .head(chronic_override_n)[product_col]
    )
    chronic_candidates = orders_df[orders_df[product_col].isin(top_products)]
    chronic = (
        chronic_candidates.sort_values(risk_col, ascending=False)
        .drop_duplicates(product_col, keep="first")
        .copy()
    )
    chronic["selection_reason"] = "chronic_override"

    remaining = orders_df.drop(chronic.index).sort_values(risk_col, ascending=False)
    fill_n = max(0, n - len(chronic))
    filled = remaining.head(fill_n).copy()
    filled["selection_reason"] = "risk_score"

    selected = pd.concat([chronic, filled])
    selected = selected.reset_index(drop=True)
    selected["rank"] = selected.index + 1
    return selected
