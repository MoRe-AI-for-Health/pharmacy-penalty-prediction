# Penalty Review Copilot (local decision-support app)

**This is a local prototype, not a deployed or hosted service.**

- Runs entirely on one computer (`127.0.0.1`). There is no public API, no cloud deployment, and no internet connection involved anywhere in this app.
- It has never been connected to a live order feed. It was built and tested by replaying the thesis's own historical, already-labeled data as if it were "this week's orders."
- **No data and no trained model are included in this repository.** The code here is the real logic from the working app, with the data files it reads left out. `core/lookups.py` and `core/pipeline.py` expect a local `./data/` folder (3 CSV files) and `core/scoring.py` expects a local model folder (`v5_xgb.pkl` + a calibrator) — neither is published here, since they come from the thesis's confidential source data. The app cannot run as-is without them.
- A couple of code comments that originally cited specific real products, IDs, or prices as worked examples have been written here in generic form instead (e.g. "one product's ID was silently reassigned"), to avoid publishing the supplier's product-level pricing history. The underlying logic they describe is unchanged.

## What it does

Takes one calendar week of pharmacy orders, scores every order for penalty risk with the thesis's trained XGBoost model, and surfaces the 100 orders most worth a human's time: current pack size and price, whether the order currently breaks the rounding rule, a suggested corrected quantity, the real flat fee, and a reason tag (why this order was flagged). A reviewer clicks "accept," "keep original," or types a quantity; the decision is saved to a local SQLite file for an audit trail.

**Advisory only.** Nothing the app does is ever written back to any upstream ordering or ERP system.

## How it's built (`api.py` + `core/`)

```
ingest.py      -> rename a freshly-received order file's columns to the internal standard names
features.py    -> the 16 features the model was trained on (ported from the thesis notebook)
lookups.py     -> current pack size / price / violation history, looked up as of the order's date
scoring.py     -> loads the trained model + calibrator, returns a calibrated risk %
suggest.py     -> plain arithmetic: is this order currently breaking the rule, and what quantity fixes it
prioritize.py  -> picks the top 100 orders to show, and classifies each one's likely root cause
pipeline.py    -> ties the stages above into one function the API calls
db.py          -> records each reviewer decision in a local SQLite file
api.py         -> FastAPI server exposing this to the frontend
frontend/      -> React + TypeScript review screen
```

## Running it (needs the private data and model files, not included here)

```bash
# backend
pip install -r requirements.txt
uvicorn api:app --reload          # http://127.0.0.1:8000

# frontend, in a separate terminal
cd frontend
npm install
npm run dev                       # http://127.0.0.1:5173
```

## Tests

`tests/test_core.py` covers the rule logic and the input-validation guards below, using made-up numbers, not the real data:

```bash
pip install pytest
pytest tests/test_core.py
```

## Security notes

Since this is a single-user local tool, these matter less in practice than they would for a shared service, but they're handled anyway:

- **Network perimeter.** The API only accepts requests whose `Host` header is `127.0.0.1`/`localhost` (`TrustedHostMiddleware`), closing a DNS-rebinding gap where a malicious page open in the same browser could otherwise reach it.
- **Input validation and resource limits.** Date ranges are checked for a real `YYYY-MM-DD` format and capped at 31 days; `n` and `chronic_override_n` are bounded; and the in-memory result cache (`core/pipeline.py`) keeps only the 50 most recently used entries instead of growing without limit.
- **Data stays off the shared path.** The real order/pricing data and the trained model never leave the local machine and are excluded from version control (see `.gitignore`); only the processing logic is published here.

## Status

This was built as a personal, after-thesis exercise in taking a trained model past the notebook stage into something a human could actually use day to day. It is not in production use. See the main [repository README](../README.md) for the model it's built on.
