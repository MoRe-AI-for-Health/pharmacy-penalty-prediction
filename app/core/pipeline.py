"""
Ties Stages 1-4 together into one function api.py can call: give it a
week, get back the review table. This is the same logic proven in
weekly_batch_test.py (120,587 real orders, 65% precision at top-100),
just packaged as a reusable function instead of a one-off script.

Simple in-process cache: computing this involves reading the 1.2 GB
label-0 file twice (once for the week's orders, once for the live
violation-rate stat), taking real time (tens of seconds), so the same
week isn't recomputed on every API call within one server run. A real
production version would precompute this on a schedule instead of on
first request, noted as a known simplification, not hidden.
"""
import numpy as np
import pandas as pd

from .features import add_month, build_pid_correction_map, apply_pid_correction
from .lookups import (
    load_pricelist, get_bpack_asof, load_violation_history,
    load_pharm_product_penalty_counts, load_product_violation_stats,
    CLEAN_DIR_DEFAULT,
)
from .scoring import load_model, score_orders
from .suggest import bb_rule_status, suggested_order_qty, real_penalty_sek
from .prioritize import select_top_n, classify_root_cause

_CACHE = {}


def _load_week_orders(week_start, week_end, clean_dir):
    lb1 = pd.read_csv(f"{clean_dir}/labeled_dataset.csv",
                       dtype={"ProductID_std": str, "PharmacyID": str}, low_memory=False)
    lb1["OrderDate"] = pd.to_datetime(lb1["OrderDate"], errors="coerce")
    week1 = lb1[(lb1["OrderDate"] >= week_start) & (lb1["OrderDate"] < week_end)].copy()

    keep_cols = ["OrderDate", "PharmacyID", "ProductID_std", "ProductName", "OrderedQty",
                 "AIP", "BPack", "pack_price", "BB_derived", "label"]
    chunks = []
    for chunk in pd.read_csv(
        f"{clean_dir}/correct_orders_label0_FIXED.csv",
        dtype={"ProductID_std": str, "PharmacyID": str}, chunksize=1_000_000, low_memory=False,
    ):
        chunk["OrderDate"] = pd.to_datetime(chunk["OrderDate"], errors="coerce")
        hit = chunk[(chunk["OrderDate"] >= week_start) & (chunk["OrderDate"] < week_end)]
        if len(hit):
            chunks.append(hit[keep_cols])
    week0 = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=keep_cols)
    week0["ratio"] = week0["OrderedQty"] / week0["BPack"].replace(0, np.nan)
    week0["remainder"] = (week0["OrderedQty"] % week0["BPack"].replace(0, np.nan)).fillna(0)

    shared = ["OrderDate", "PharmacyID", "ProductID_std", "ProductName", "OrderedQty",
              "AIP", "BPack", "pack_price", "BB_derived", "ratio", "remainder", "label"]
    return pd.concat([week1[shared], week0[shared]], ignore_index=True)


def build_review_table(week_start, week_end, n=100, chronic_override_n=20,
                        clean_dir=CLEAN_DIR_DEFAULT, use_cache=True):
    """Runs Stages 1-4 for one week and returns the review table, matching
    the column schema in project_penalty_review_copilot.md: Rank, Product,
    Supplier, Risk %, Root Cause, Times Penalized, Last Penalized,
    BB Rule Status, Current BPack Size, Pack Price, Current Ordered Qty,
    Suggested Order Qty, Est. Penalty Exposure, selection_reason.
    """
    cache_key = (week_start, week_end, n, chronic_override_n)
    if use_cache and cache_key in _CACHE:
        return _CACHE[cache_key].copy()

    orders = _load_week_orders(week_start, week_end, clean_dir)
    pricelist = load_pricelist(clean_dir)
    pid_map = build_pid_correction_map(orders, pricelist)
    orders = apply_pid_correction(orders, pid_map)

    orders = get_bpack_asof(orders, pricelist)
    history = load_violation_history(clean_dir)
    orders = orders.merge(history, on="ProductID_std", how="left")
    orders["times_penalized"] = orders["times_penalized"].fillna(0).astype(int)

    pharm_prod_counts = load_pharm_product_penalty_counts(clean_dir)
    violation_stats = load_product_violation_stats(clean_dir)
    orders = orders.merge(pharm_prod_counts, on=["PharmacyID", "ProductID_std"], how="left")
    orders = orders.merge(violation_stats[["ProductID_std", "product_violation_rate"]],
                           on="ProductID_std", how="left")
    orders["pharm_prod_hist_penalties"] = orders["pharm_prod_hist_penalties"].fillna(0)
    orders["product_violation_rate"] = orders["product_violation_rate"].fillna(0)

    model, calibrator = load_model()
    upcoming_signal = (orders["current_upcoming_bpack"].fillna(orders["BPack"]) != orders["current_bpack"]).astype(int)
    orders = score_orders(orders, model, calibrator, historical_defaults={"upcoming_bpack_signal": upcoming_signal})

    top = select_top_n(orders, n=n, chronic_override_n=chronic_override_n).copy()

    safe_bpack = top["current_bpack"].where(~top["identity_uncertain"])
    safe_price = top["current_pack_price"].where(~top["identity_uncertain"])
    top["bb_status_now"] = top.apply(
        lambda r: bb_rule_status(r["OrderedQty"], safe_bpack[r.name], safe_price[r.name]), axis=1)
    top.loc[top["identity_uncertain"], "bb_status_now"] = "ID_UNVERIFIED"

    # Only suggest a fix when there's actually something to fix. Found by
    # testing the real API response (2026-08-23): an "Exited Zone" order
    # with bb_status_now="PASS" (exempt, price now >= 500) was still
    # showing a suggested_qty, confidently "fixing" an order that was
    # already fine. A suggestion only makes sense when bb_status_now is
    # actually FAIL.
    needs_fix = top["bb_status_now"] == "FAIL"
    top["suggested_qty"] = None
    top.loc[needs_fix, "suggested_qty"] = top.loc[needs_fix].apply(
        lambda r: suggested_order_qty(r["OrderedQty"], safe_bpack[r.name]), axis=1)

    # The REAL penalty fee, not an estimate: a flat 18.50 SEK whenever the
    # order is actually breaking the rule right now, verified against
    # every real penalized order line on record (see suggest.py). Replaces
    # the earlier quantity-value proxy, which measured the wrong thing.
    top["penalty_sek"] = top["bb_status_now"].apply(real_penalty_sek)

    lb1_all = pd.read_csv(f"{clean_dir}/labeled_dataset.csv", usecols=["ProductID_std", "OrderDate", "label"],
                           dtype={"ProductID_std": str}, low_memory=False)
    lb1_all["OrderDate"] = pd.to_datetime(lb1_all["OrderDate"], errors="coerce")
    lb1_all["month"] = lb1_all["OrderDate"].dt.to_period("M").astype(str)
    lb1_all = apply_pid_correction(lb1_all, pid_map)
    all_months = sorted(lb1_all["month"].dropna().unique())
    pen_only = lb1_all[lb1_all["label"] == 1]

    def tag_row(row):
        monthly = pen_only[pen_only["ProductID_std"] == row["ProductID_std"]].groupby("month").size()
        return classify_root_cause(
            row["ProductID_std"], pricelist, monthly,
            bb_rule_currently_failing=(row["bb_status_now"] == "FAIL"),
            all_months=all_months, product_name=row["ProductName"],
        )

    top["root_cause"] = top.apply(tag_row, axis=1)
    top["batch_week"] = week_start

    if use_cache:
        _CACHE[cache_key] = top.copy()
    return top
