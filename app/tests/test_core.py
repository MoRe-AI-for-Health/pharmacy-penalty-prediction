"""
Small tests on made-up numbers, not the real order/pricing data (which
isn't published here, see ../README.md). These exist to show the rule
logic and the input-validation guards behave as documented, not to
reproduce the thesis's real-data test suite.

Run with: pytest app/tests/test_core.py (from the repo root, with the
app's requirements installed).
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.suggest import bb_rule_status, suggested_order_qty, real_penalty_sek
from core.prioritize import select_top_n
from core.pipeline import _validate_week_range, InvalidWeekRange, MAX_WEEK_SPAN_DAYS


# --- suggest.py: plain arithmetic, no model involved ---

def test_bb_rule_fails_on_uneven_pack_below_threshold():
    # pack_price (the whole-pack price) is 200 SEK, under the 500 SEK
    # threshold, and 45 isn't a multiple of the pack size (20)
    assert bb_rule_status(ordered_qty=45, bpack=20, pack_price=200) == "FAIL"


def test_bb_rule_passes_when_quantity_is_a_clean_multiple():
    assert bb_rule_status(ordered_qty=40, bpack=20, pack_price=200) == "PASS"


def test_bb_rule_passes_above_the_price_threshold_regardless_of_remainder():
    # pack_price (whole pack, not unit price) is 600 SEK, at/above the
    # 500 SEK threshold, so the rounding rule doesn't apply here at all
    assert bb_rule_status(ordered_qty=45, bpack=20, pack_price=600) == "PASS"


def test_bb_rule_unknown_without_a_pack_size():
    assert bb_rule_status(ordered_qty=45, bpack=None, pack_price=10) == "UNKNOWN"


def test_suggested_qty_rounds_to_nearest_pack_multiple():
    assert suggested_order_qty(ordered_qty=45, bpack=20) == 40  # nearest: 40 vs 60
    assert suggested_order_qty(ordered_qty=45, bpack=20, direction="up") == 60
    assert suggested_order_qty(ordered_qty=45, bpack=20, direction="down") == 40


def test_real_penalty_fee_only_applies_on_an_actual_failure():
    assert real_penalty_sek("FAIL") == 18.50
    assert real_penalty_sek("PASS") is None


# --- prioritize.py: made-up orders, just enough columns to exercise the rule ---

def test_select_top_n_keeps_chronic_offenders_even_at_low_risk():
    pd = pytest.importorskip("pandas")
    orders = pd.DataFrame({
        "ProductID_std": ["A", "B", "C"],
        "times_penalized": [50, 0, 0],
        "risk_pct": [0.05, 0.9, 0.8],  # A is low risk but a known repeat offender
    })
    top = select_top_n(orders, n=2, chronic_override_n=1)
    assert "A" in top["ProductID_std"].values
    assert (top.loc[top["ProductID_std"] == "A", "selection_reason"] == "chronic_override").all()


# --- pipeline.py: the input-validation guard added around the date range ---

def test_valid_week_range_passes():
    _validate_week_range("2026-01-01", "2026-01-08")  # should not raise


def test_rejects_malformed_dates():
    with pytest.raises(InvalidWeekRange):
        _validate_week_range("not-a-date", "2026-01-08")


def test_rejects_end_before_start():
    with pytest.raises(InvalidWeekRange):
        _validate_week_range("2026-01-08", "2026-01-01")


def test_rejects_a_range_longer_than_the_allowed_span():
    start = datetime(2026, 1, 1)
    too_far = start + timedelta(days=MAX_WEEK_SPAN_DAYS + 1)
    with pytest.raises(InvalidWeekRange):
        _validate_week_range(start.strftime("%Y-%m-%d"), too_far.strftime("%Y-%m-%d"))
