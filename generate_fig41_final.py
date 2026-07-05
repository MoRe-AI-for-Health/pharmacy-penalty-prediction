"""
Figure 4.1 — PR Curves, final version
- Model names only in legend (no inline AUC — see Table 4.1)
- Caption points reader to Table 4.1 for exact values
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np, joblib, warnings, time
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, precision_score, recall_score

CLEAN_DIR = r'S:\THESIS\Kronans_Data\0Clean_DATA'
MODEL_DIR = r'S:\THESIS\Kronans_Data\results\models_v4'
OUT       = r'S:\THESIS\figures\fig41_pr_curves.png'

F13 = ['BB_derived','ratio','qty_gap_norm','BPack','pack_price','OrderedQty',
       'order_value','bb_rule_flag','log_aip','log_bpack','log_order_val',
       'bb_x_gap','price_to_threshold']

def add_month(df):
    df = df.copy()
    df['OrderDate'] = pd.to_datetime(df['OrderDate'], errors='coerce')
    df['month'] = df['OrderDate'].dt.to_period('M').astype(str)
    return df

def engineer(df):
    df = df.copy()
    df['order_value']        = df['AIP'] * df['OrderedQty']
    df['qty_gap_norm']       = df['remainder'] / df['BPack'].clip(lower=1)
    df['bb_rule_flag']       = ((df['pack_price']<500)&(df['remainder']>0)).astype(int)
    df['log_aip']            = np.log1p(df['AIP'])
    df['log_bpack']          = np.log1p(df['BPack'])
    df['log_order_val']      = np.log1p(df['order_value'])
    df['bb_x_gap']           = df['BB_derived'] * df['qty_gap_norm']
    df['price_to_threshold'] = (500 - df['pack_price']).clip(lower=0) / 500
    return df

print('Loading March 2026 test data...')
t0 = time.time()
r1 = pd.read_csv(f'{CLEAN_DIR}/labeled_dataset.csv', dtype={'ProductID_std':str}, low_memory=False)
r0 = pd.read_csv(f'{CLEAN_DIR}/correct_orders_label0_FIXED.csv', dtype={'ProductID_std':str}, low_memory=False)
r1 = add_month(r1); r0 = add_month(r0)

tl1 = r1[r1['month']=='2026-03'].copy()
tl0 = r0[r0['month']=='2026-03'].copy()
tl0['label']=0; tl0['noisy_label']=0; tl0['oriola_bb_mistake']=0
tl0['ratio']     = tl0['OrderedQty'] / tl0['BPack'].replace(0, np.nan)
tl0['remainder'] = (tl0['OrderedQty'] % tl0['BPack'].replace(0, np.nan)).fillna(0)

test = pd.concat([tl1, tl0], ignore_index=True)
test['BB_derived'] = (test['pack_price'] < 500).astype(float)
test = engineer(test)
X = test[F13].fillna(0).values
y = test['label'].fillna(0).astype(int).values
print(f'  {len(test):,} rows  pos={y.mean()*100:.2f}%  ({time.time()-t0:.0f}s)')

print('Loading models & generating curves...')
# (name, model, color, linestyle, linewidth)
models_cfg = [
    ('Random Forest',  joblib.load(f'{MODEL_DIR}/v4_rf.pkl'),  '#1F3864', '-',  2.2),
    ('XGBoost',        joblib.load(f'{MODEL_DIR}/v4_xgb.pkl'), '#2F75B6', '-',  1.8),
    ('Logistic Reg.',  joblib.load(f'{MODEL_DIR}/v4_lr.pkl'),  '#7F7F7F', '--', 1.5),
    ('LightGBM',       joblib.load(f'{MODEL_DIR}/v4_lgb.pkl'), '#ED7D31', '-',  1.5),
]

fig, ax = plt.subplots(figsize=(8, 6.5))

for name, model, color, ls, lw in models_cfg:
    prob = model.predict_proba(X)[:, 1]
    prec, rec, _ = precision_recall_curve(y, prob)
    auc = average_precision_score(y, prob)
    # Legend: name only — exact AUC values in Table 4.1
    ax.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=name)
    print(f'  {name}: PR-AUC = {auc:.4f}')

# BB Rule as a single operating point
bb_scores = X[:, F13.index('bb_rule_flag')].astype(float)
bb_auc  = average_precision_score(y, bb_scores)
bb_pred = (bb_scores > 0).astype(int)
bb_prec = precision_score(y, bb_pred, zero_division=0)
bb_rec  = recall_score(y, bb_pred, zero_division=0)
ax.scatter([bb_rec], [bb_prec], marker='D', color='#C00000', s=100, zorder=6,
           label='BB Rule baseline')
print(f'  BB Rule: PR-AUC = {bb_auc:.4f}  Prec={bb_prec:.3f}  Rec={bb_rec:.3f}')

# Random baseline
ax.axhline(y.mean(), color='#BBBBBB', linestyle=':', linewidth=1.2,
           label=f'Random selection ({y.mean():.4f})')

# Operational budget annotation
ax.axvline(0.124, color='#555555', linestyle='--', linewidth=0.8, alpha=0.6)
ax.text(0.127, 0.92, 'RF R@K=1,000\n(12.4% recall)', fontsize=7.5,
        color='#333333', va='top')

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title(
    'Figure 4.1. Precision-Recall Curves — March 2026 Test Set\n'
    '(positive rate = 0.98%,  weighted training,  exact PR-AUC in Table 4.1)',
    fontsize=10.5, fontweight='bold'
)
ax.legend(fontsize=10, loc='upper right', framealpha=0.92)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight')
plt.close()
print(f'\nSaved: {OUT}')
