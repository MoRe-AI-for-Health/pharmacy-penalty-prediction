"""
Structured reference lookups: exact-key lookups against real data, no AI,
no embeddings, no vector database. See project_penalty_review_copilot.md,
"Data and retrieval architecture: three tiers" for why this is the right
tool for this job (a product's pack size has exactly one right answer,
found by matching an ID, not by searching for meaning).

Three data sources, all real files already produced by the thesis pipeline
(not included in this public copy; see the app README):
- supplier_pricelist.csv: the supplier's weekly price list. Each row is a
  snapshot on a ListDate, so "what was the pack size on this date" is a
  real, answerable question, not a guess.
- labeled_dataset.csv: every order that was ever penalized (label=1).
- correct_orders_label0_FIXED.csv: every order that did NOT get
  penalized (label=0), 1.2 GB, only ever read with usecols and/or in
  chunks, never loaded whole.
"""
import pandas as pd

CLEAN_DIR_DEFAULT = "./data"


def load_pricelist(clean_dir=CLEAN_DIR_DEFAULT):
    """Load the supplier price list with its full weekly history."""
    pricelist = pd.read_csv(
        f"{clean_dir}/supplier_pricelist.csv",
        usecols=["ProductID_std", "ListDate", "ProductName", "Supplier",
                 "AIP", "BPack", "UpcomingBPack"],
        low_memory=False, dtype={"ProductID_std": str},
    )
    pricelist["ListDate"] = pd.to_datetime(pricelist["ListDate"], errors="coerce")
    pricelist = pricelist.dropna(subset=["BPack", "ListDate"]).sort_values("ListDate")
    return pricelist


def get_bpack_asof(orders_df, pricelist_df, id_col="ProductID_std", date_col="OrderDate",
                    name_col="ProductName"):
    """For each order, find the most recent price-list entry at or before
    the order's date. Same merge_asof pattern as FinalProcess.ipynb Cell
    05b, just packaged as a standalone function instead of inline notebook
    code. Adds columns: current_bpack, current_upcoming_bpack,
    current_pack_price, current_product_name, current_supplier.

    IMPORTANT, found by testing against real data, not a hypothetical:
    the supplier RECYCLES ProductID_std values. The same numeric code can
    belong to a completely different product months later (a real
    example found during testing: one ID pointed to the same product for
    months, then was silently reassigned to a completely unrelated
    product, with no connection to the original item at all). Looking up
    "the latest known pack size for this ID" without checking the
    product name is still the same product is genuinely dangerous, not a
    theoretical edge case: in a real sample of orders, a majority of
    order lines, across dozens of distinct products, hit an ID that had
    been silently reassigned by the time of the "latest" lookup. This
    function guards against that by adding an `identity_uncertain`
    column: True whenever the order's own product name doesn't match the
    name the ID currently resolves to, meaning the other returned
    columns (current_bpack etc.) should NOT be trusted for that row.
    Callers must check this column before using the lookup. EAN
    (barcode) was checked as a more reliable alternative to product-name
    matching, but it was populated on too small a share of the real
    price-list file to be usable.
    """
    left = orders_df[[id_col, date_col]].copy()
    left[date_col] = pd.to_datetime(left[date_col], errors="coerce")
    left["_orig"] = left.index
    left_valid = left.dropna(subset=[date_col]).sort_values(date_col)

    right = pricelist_df.rename(columns={
        "BPack": "current_bpack",
        "UpcomingBPack": "current_upcoming_bpack",
        "AIP": "current_unit_price",
        "ProductName": "current_product_name",
        "Supplier": "current_supplier",
    })

    merged = pd.merge_asof(
        left_valid, right,
        left_on=date_col, right_on="ListDate",
        by=id_col, direction="backward",
    )
    merged = merged.set_index("_orig")
    # pack_price (the number the 500 SEK BB-rule threshold is compared
    # against) is the whole-pack price, AIP * BPack, not AIP alone.
    merged["current_pack_price"] = merged["current_unit_price"] * merged["current_bpack"]
    out_cols = ["current_bpack", "current_upcoming_bpack", "current_unit_price",
                "current_pack_price", "current_product_name", "current_supplier"]
    result = orders_df.copy()
    for col in out_cols:
        result[col] = merged[col].reindex(result.index)

    if name_col in orders_df.columns:
        has_match = result["current_product_name"].notna()
        own_name = result[name_col].astype(str).str.strip().str.upper()
        found_name = result["current_product_name"].astype(str).str.strip().str.upper()
        result["identity_uncertain"] = has_match & (own_name != found_name)
    else:
        # No product name to check against, can't rule out ID recycling,
        # treat as uncertain rather than silently trusting the ID alone.
        result["identity_uncertain"] = True
    return result


def load_violation_history(clean_dir=CLEAN_DIR_DEFAULT):
    """Per-product violation history for display in the review table
    ("Times Penalized", "Last Penalized"). This is a full-history, all-time
    count meant for a human to read, not the leakage-safe, cumulative-up-
    to-that-month version the model itself was trained on
    (product_violation_rate in FinalProcess.ipynb Cell 05b). Different
    purpose, different (simpler) calculation.
    """
    df = pd.read_csv(
        f"{clean_dir}/labeled_dataset.csv",
        usecols=["ProductID_std", "OrderDate", "label"],
        dtype={"ProductID_std": str}, low_memory=False,
    )
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
    penalized = df[df["label"] == 1]
    history = (
        penalized.groupby("ProductID_std")
        .agg(times_penalized=("label", "count"), last_penalized=("OrderDate", "max"))
        .reset_index()
    )
    return history


def load_pharm_product_penalty_counts(clean_dir=CLEAN_DIR_DEFAULT):
    """All-time count of penalties for each (PharmacyID, ProductID_std)
    pair, "has this exact pharmacy gotten this exact product wrong
    before, and how often." This is the LIVE version of the model's
    pharm_prod_hist_penalties feature, for scoring a new order today.

    Deliberately NOT the same calculation as FinalProcess.ipynb Cell 05b
    (which builds a leakage-safe, cumulative-up-to-that-month version for
    TRAINING). Leakage is a training/evaluation concern: it means "don't
    let the model see the future when learning from the past." Scoring a
    brand-new order that hasn't happened yet is the opposite situation,
    using ALL real history available today is exactly correct there, not
    leakage.
    """
    pen = pd.read_csv(
        f"{clean_dir}/labeled_dataset.csv",
        usecols=["ProductID_std", "PharmacyID"],
        dtype={"ProductID_std": str, "PharmacyID": str}, low_memory=False,
    )
    counts = (
        pen.groupby(["PharmacyID", "ProductID_std"])
        .size()
        .rename("pharm_prod_hist_penalties")
        .reset_index()
    )
    return counts


def load_product_violation_stats(clean_dir=CLEAN_DIR_DEFAULT):
    """All-time violation rate for each product: of every order ever
    placed for this product (penalized or not), what share got
    penalized. This is the LIVE version of the model's
    product_violation_rate feature.

    Needs the 1.2 GB label-0 file (every order that did NOT get
    penalized) as the denominator, read in chunks with only the ID
    column to keep memory sane (tested: ~8 million rows in ~13 seconds
    this way).
    """
    pen = pd.read_csv(
        f"{clean_dir}/labeled_dataset.csv",
        usecols=["ProductID_std"],
        dtype={"ProductID_std": str}, low_memory=False,
    )
    penalized_counts = pen.groupby("ProductID_std").size()

    clean_counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(
        f"{clean_dir}/correct_orders_label0_FIXED.csv",
        usecols=["ProductID_std"], dtype={"ProductID_std": str},
        chunksize=1_000_000, low_memory=False,
    ):
        c = chunk.groupby("ProductID_std").size()
        clean_counts = clean_counts.add(c, fill_value=0)

    total_orders = penalized_counts.add(clean_counts, fill_value=0)
    stats = pd.DataFrame({
        "total_penalized": penalized_counts,
        "total_orders": total_orders,
    }).fillna(0)
    stats["product_violation_rate"] = (
        stats["total_penalized"] / stats["total_orders"].replace(0, pd.NA)
    ).fillna(0)
    return stats.reset_index().rename(columns={"index": "ProductID_std"})
