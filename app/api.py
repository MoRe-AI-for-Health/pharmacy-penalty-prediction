"""
Station 6, "the Front Desk". A local web service (FastAPI) that lets a
frontend ask for the review table and record reviewer decisions, without
needing to know anything about Python, pandas, or where the data files
live. Runs entirely on this machine: `uvicorn api:app --host 127.0.0.1`
listens only on localhost, nothing here calls out to the internet.

Two ways to run this:
- Development: `uvicorn api:app --reload` here, AND `npm run dev` in
  frontend/ separately (two processes, two ports, live-reloads on edit).
- Production / "double-click" mode: build the frontend once
  (`npm run build` in frontend/), then just `uvicorn api:app`, ONE
  process serves both the API and the built screen, at
  http://127.0.0.1:8000. This is what the launcher script uses.
"""
import math
import os
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.db import get_connection, save_decision, get_decisions, acceptance_rate
from core.pipeline import build_review_table, InvalidWeekRange

app = FastAPI(title="Penalty Review Copilot API")

# Rejects any request whose Host header isn't one of these, closing the
# DNS-rebinding gap: without this, a page open in the same browser on a
# different (malicious) site could still reach this API by sending
# requests that claim to be for 127.0.0.1, since the browser doesn't
# enforce same-origin on the way OUT, only on reading the response back.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

# Local frontend dev server only (Vite's default port). This is still
# entirely on-machine, "cross-origin" here just means "different port on
# localhost," not a connection to the outside world.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_conn():
    """Reads the DB path from REVIEW_DB_PATH at call time, not import
    time, so tests can point this at a throwaway database (see
    test_api.py) without touching the real decisions file.
    """
    path = os.environ.get("REVIEW_DB_PATH")
    return get_connection(path) if path else get_connection()


def _clean_for_json(df: pd.DataFrame):
    """NaN/NaT don't survive JSON, FastAPI would otherwise error on them.
    Converts to None, which becomes JSON null, the normal, safe way to
    represent "no value" over the wire.
    """
    df = df.where(pd.notnull(df), None)
    records = df.to_dict(orient="records")
    for row in records:
        for k, v in row.items():
            if isinstance(v, float) and math.isnan(v):
                row[k] = None
    return records


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/review-table")
def review_table(
    week_start: str,
    week_end: str,
    n: int = Query(100, ge=1, le=500),
    chronic_override_n: int = Query(20, ge=0, le=200),
):
    """Returns the review table for one week. Dates as 'YYYY-MM-DD'.
    Computed fresh the first time a week is asked for, cached in memory
    after that (see core/pipeline.py), so repeat calls are fast.

    `n` and `chronic_override_n` are bounded above so a caller can't make
    one request hold an unbounded amount of memory. `week_start`/
    `week_end` are checked in build_review_table (date format, sane
    range) rather than here, so the same check applies whether this is
    called from the API or directly from a script.
    """
    try:
        table = build_review_table(week_start, week_end, n=n, chronic_override_n=chronic_override_n)
    except InvalidWeekRange as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Data file not found: {e}")
    display_cols = [
        "rank", "ProductName", "current_supplier", "risk_pct", "root_cause",
        "times_penalized", "last_penalized", "bb_status_now", "current_bpack",
        "current_pack_price", "OrderedQty", "suggested_qty", "penalty_sek",
        "selection_reason", "ProductID_std", "PharmacyID", "OrderDate", "batch_week",
    ]
    available = [c for c in display_cols if c in table.columns]
    return {"week_start": week_start, "week_end": week_end, "count": len(table),
            "rows": _clean_for_json(table[available])}


class DecisionIn(BaseModel):
    batch_week: str
    product_id: str
    decision: Literal["accept_suggestion", "keep_original", "custom"]
    pharmacy_id: Optional[str] = None
    product_name: Optional[str] = None
    order_date: Optional[str] = None
    risk_pct: Optional[float] = None
    root_cause: Optional[str] = None
    ordered_qty: Optional[float] = None
    suggested_qty: Optional[float] = None
    final_qty: Optional[float] = None
    notes: Optional[str] = None


@app.post("/decisions")
def create_decision(decision: DecisionIn):
    conn = _get_conn()
    try:
        new_id = save_decision(conn, **decision.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        conn.close()
    return {"id": new_id}


@app.get("/decisions")
def list_decisions(batch_week: Optional[str] = None):
    conn = _get_conn()
    try:
        df = get_decisions(conn, batch_week=batch_week)
    finally:
        conn.close()
    return {"count": len(df), "rows": _clean_for_json(df)}


@app.get("/decisions/acceptance-rate")
def get_acceptance_rate(batch_week: Optional[str] = None):
    conn = _get_conn()
    try:
        rate = acceptance_rate(conn, batch_week=batch_week)
    finally:
        conn.close()
    return {"batch_week": batch_week, "acceptance_rate": rate}


# Serves the built frontend, if it exists. Mounted LAST and at "/" on
# purpose: FastAPI matches the explicit routes above (/health,
# /review-table, ...) first, anything left over falls through to this and
# serves the screen. html=True means unmatched paths still return
# index.html, so this can't shadow the API routes.
_frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"
if _frontend_dist.exists():
    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
