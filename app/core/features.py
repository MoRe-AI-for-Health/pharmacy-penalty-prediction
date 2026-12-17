"""
Feature engineering, ported unchanged from FinalProcess.ipynb (Cells 02 and 04).

Why unchanged: the model (v5_xgb.pkl) was trained on features built by these
exact functions. If the app computed features even slightly differently, the
model would see different numbers than it learned on, and its risk scores
would quietly become wrong. Copying the logic exactly, instead of rewriting
it, is what keeps "scoring a new order" consistent with "how the model was
trained and evaluated" in the thesis.
"""
import numpy as np
import pandas as pd

# ProductIDs known to be billing-system errors, not real penalties.
# Same list as FinalProcess.ipynb Cell 01.
BILLING_ERR = {'01301781', '778006'}

# The F16 feature set the model was trained on (FinalProcess.ipynb Cell 01).
F16 = [
    'BB_derived', 'ratio', 'qty_gap_norm',
    'BPack', 'pack_price', 'OrderedQty', 'order_value',
    'bb_rule_flag',
    'log_aip', 'log_bpack', 'log_order_val',
    'bb_x_gap', 'price_to_threshold',
    'upcoming_bpack_signal',
    'pharm_prod_hist_penalties',
    'product_violation_rate',
]


def add_month(df, col='OrderDate'):
    """Add a 'month' column (e.g. '2026-03') used for time-based lookups."""
    df = df.copy()
    df[col] = pd.to_datetime(df[col], errors='coerce')
    df['month'] = df[col].dt.to_period('M').astype(str)
    return df


def make_weights(df):
    """Sample weights used during training (down-weights known-noisy labels).
    Only needed if you're retraining, not for scoring new orders, kept here
    so this module matches the notebook's Cell 02 one-to-one.
    """
    w = np.ones(len(df), dtype=float)
    if 'oriola_bb_mistake' in df.columns:
        w[df['oriola_bb_mistake'].fillna(0) == 1] = 0.7
    if 'noisy_label' in df.columns:
        noisy = (df['noisy_label'].fillna(0) == 1) & (~df['ProductID_std'].isin(BILLING_ERR))
        w[noisy] = 0.5
        bill = (df['noisy_label'].fillna(0) == 1) & df['ProductID_std'].isin(BILLING_ERR)
        w[bill] = 0.3
    return w


def engineer_features(df):
    """Build the 13 base F16 features from raw order columns.

    Needs these raw columns already present: AIP, OrderedQty, remainder,
    BPack, pack_price, BB_derived.

    The remaining 3 F16 features (upcoming_bpack_signal,
    pharm_prod_hist_penalties, product_violation_rate) are NOT built here,
    they need lookups.py, because they depend on the supplier price-list
    history and the order's own violation history, not just the order row
    itself. See lookups.py.
    """
    df = df.copy()
    df['order_value'] = df['AIP'] * df['OrderedQty']
    df['qty_gap_norm'] = df['remainder'] / df['BPack'].clip(lower=1)
    df['bb_rule_flag'] = ((df['pack_price'] < 500) & (df['remainder'] > 0)).astype(int)
    df['log_aip'] = np.log1p(df['AIP'])
    df['log_bpack'] = np.log1p(df['BPack'])
    df['log_order_val'] = np.log1p(df['order_value'])
    df['bb_x_gap'] = df['BB_derived'] * df['qty_gap_norm']
    df['price_to_threshold'] = (500 - df['pack_price']).clip(lower=0) / 500
    _base = [
        'BB_derived', 'ratio', 'qty_gap_norm',
        'BPack', 'pack_price', 'OrderedQty', 'order_value',
        'bb_rule_flag', 'log_aip', 'log_bpack', 'log_order_val',
        'bb_x_gap', 'price_to_threshold',
    ]
    df[_base] = df[_base].fillna(0)
    return df


# --- ProductID standardization (FinalProcess.ipynb Cell 04) ---
# Different source files write the same product's ID with different
# leading-zero padding. This maps the odd variants onto the ID used in the
# supplier price list, so a lookup by ProductID_std actually finds a match.

def _pid_candidates(pid):
    pid = str(pid).strip()
    opts = set()
    stripped = pid.lstrip('0')
    opts.add(stripped)
    if len(pid) == 8:
        opts.update([stripped.zfill(7), stripped.zfill(6)])
    if len(pid) == 6:
        for length in [2, 3, 4, 5]:
            opts.add(stripped.zfill(length))
    opts.discard('')
    opts.discard(pid)
    return opts


def build_pid_correction_map(label1_df, pricelist_df):
    pl_pids = set(pricelist_df['ProductID_std'].dropna().unique())
    l1_pids = set(label1_df['ProductID_std'].dropna().unique())
    missing = l1_pids - pl_pids
    pid_map = {}
    for pid in missing:
        match = _pid_candidates(pid) & pl_pids
        if match:
            pid_map[pid] = sorted(match)[0]
    return pid_map


def apply_pid_correction(df, pid_map):
    if not pid_map:
        return df
    df = df.copy()
    df['ProductID_std'] = df['ProductID_std'].map(lambda x: pid_map.get(str(x), x))
    return df
