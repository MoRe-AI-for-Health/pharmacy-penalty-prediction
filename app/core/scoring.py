"""
Loads the real trained model (v5_xgb.pkl) and scores a dataframe of orders.

This is Tier 1 from project_penalty_review_copilot.md: the only piece of
this whole system that is a machine-learning model, everything else in
this app (lookups.py, suggest.py) is plain code. Keeping that boundary
clear matters: this file is the only place that needs retraining when new
labeled order data comes in, the rest of the app doesn't change.
"""
import joblib
import pandas as pd

from .features import F16, engineer_features

MODEL_DIR_DEFAULT = r"S:\THESIS\Kronans_Data\results\models_v5"


def load_model(model_dir=MODEL_DIR_DEFAULT):
    """Load the canonical model and its probability calibrator.

    v5_xgb.pkl: the trained XGBoost classifier (best of the 4 models
    benchmarked in the thesis, see model_training memory).
    v5_xgb_platt_calibrator.pkl: a small extra model that converts XGB's
    raw score into a calibrated probability, i.e. a "Risk %" that actually
    means what it says (a 0.7 should really be about 70% likely), fitted
    on the validation set, never on the model's own training data.
    """
    model = joblib.load(f"{model_dir}/v5_xgb.pkl")
    calibrator = joblib.load(f"{model_dir}/v5_xgb_platt_calibrator.pkl")
    return model, calibrator


def score_orders(orders_df, model, calibrator, historical_defaults=None):
    """Score a dataframe of orders. Expects the raw columns engineer_features
    needs (AIP, OrderedQty, remainder, BPack, pack_price, BB_derived, ratio),
    plus the 3 historical F16 features already attached
    (upcoming_bpack_signal, pharm_prod_hist_penalties,
    product_violation_rate). Pass `historical_defaults` (a dict of column ->
    fill value, normally all 0) if those 3 columns aren't wired up yet, see
    the smoke test for how this is used as a first-pass placeholder.

    Returns the input dataframe with two new columns: xgb_raw_score and
    risk_pct (the calibrated 0-1 probability, this is what the review
    table's "Risk %" column should show).
    """
    df = engineer_features(orders_df)

    if historical_defaults:
        for col, val in historical_defaults.items():
            if col not in df.columns:
                df[col] = val

    missing = [c for c in F16 if c not in df.columns]
    if missing:
        raise ValueError(f"Missing F16 features, cannot score: {missing}")

    X = df[F16].fillna(0)
    raw_score = model.predict_proba(X)[:, 1]
    risk_pct = calibrator.predict_proba(raw_score.reshape(-1, 1))[:, 1]

    df["xgb_raw_score"] = raw_score
    df["risk_pct"] = risk_pct
    return df
