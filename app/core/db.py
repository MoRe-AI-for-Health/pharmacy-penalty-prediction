"""
Station 5, "the Notebook": a small local SQLite file that records what a
human reviewer decided about each flagged order. Plain sqlite3 (built
into Python, no extra dependency), one table, no server to install or run.

This is the audit trail the rest of the plan leans on: it's what lets us
later report "the agent's suggestions were accepted X% of the time" (a
trust metric for Kronans), and it's the only place in the whole app that
writes anything, everything upstream (scoring, prioritizing) only reads.
"""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DB_PATH_DEFAULT = Path(__file__).resolve().parent.parent / "review_decisions.db"

VALID_DECISIONS = {"accept_suggestion", "keep_original", "custom"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviewer_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_week TEXT NOT NULL,
    pharmacy_id TEXT,
    product_id TEXT NOT NULL,
    product_name TEXT,
    order_date TEXT,
    risk_pct REAL,
    root_cause TEXT,
    ordered_qty REAL,
    suggested_qty REAL,
    decision TEXT NOT NULL,
    final_qty REAL,
    notes TEXT,
    decided_at TEXT NOT NULL
);
"""


def get_connection(db_path=DB_PATH_DEFAULT):
    """Opens (creating if needed) the local decisions database. Safe to
    call this every time, CREATE TABLE IF NOT EXISTS is a no-op once the
    table already exists.
    """
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def save_decision(conn, *, batch_week, product_id, decision, pharmacy_id=None,
                   product_name=None, order_date=None, risk_pct=None, root_cause=None,
                   ordered_qty=None, suggested_qty=None, final_qty=None, notes=None):
    """Records one reviewer decision. `decision` must be one of:
    "accept_suggestion" (use the app's suggested quantity),
    "keep_original" (leave the order as it was),
    "custom" (reviewer typed in their own number, pass it as final_qty).

    If final_qty isn't given, it's filled in automatically for the first
    two decision types (accept -> suggested_qty, keep -> ordered_qty), so
    the caller doesn't have to repeat a number that's already implied by
    the decision itself. "custom" always requires an explicit final_qty.
    """
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {sorted(VALID_DECISIONS)}, got {decision!r}")
    if decision == "custom" and final_qty is None:
        raise ValueError("decision='custom' requires an explicit final_qty")
    if final_qty is None:
        final_qty = suggested_qty if decision == "accept_suggestion" else ordered_qty

    conn.execute(
        """INSERT INTO reviewer_decisions
           (batch_week, pharmacy_id, product_id, product_name, order_date, risk_pct,
            root_cause, ordered_qty, suggested_qty, decision, final_qty, notes, decided_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (batch_week, pharmacy_id, product_id, product_name, order_date, risk_pct,
         root_cause, ordered_qty, suggested_qty, decision, final_qty, notes,
         datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return conn.execute("SELECT last_insert_rowid()").fetchone()[0]


def get_decisions(conn, batch_week=None):
    """Reads decisions back as a DataFrame, optionally filtered to one week."""
    query = "SELECT * FROM reviewer_decisions"
    params = ()
    if batch_week is not None:
        query += " WHERE batch_week = ?"
        params = (batch_week,)
    return pd.read_sql_query(query, conn, params=params)


def acceptance_rate(conn, batch_week=None):
    """Share of decisions where the reviewer accepted the app's suggestion
    as-is. None if there are no decisions yet to compute a rate from.
    """
    df = get_decisions(conn, batch_week=batch_week)
    if df.empty:
        return None
    return float((df["decision"] == "accept_suggestion").mean())
