"""
Figure 4.2 — Feature Importance Bar Chart (RF MDI + XGB SHAP)
Generated from Table 4.5 values in the thesis.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Exact data from Table 4.5 in the thesis
features = [
    'bb_x_gap', 'product_violation_rate', 'log_aip', 'price_to_threshold',
    'pack_price', 'bb_rule_flag', 'order_value', 'BPack',
    'pharm_prod_hist_penalties', 'qty_gap_norm', 'log_order_val',
    'log_bpack', 'ratio', 'OrderedQty', 'BB_derived', 'upcoming_bpack_signal'
]
rf_mdi  = [14.3, 24.1,  8.7,  7.5,  7.6, 8.2, 5.0, 2.7, 5.7, 2.7, 5.2, 3.1, 2.4, 2.5, 0.1, 0.2]
xgb_shap= [35.8,  6.4, 17.2, 11.5,  9.9, 3.0, 4.3, 6.1, 0.4, 3.2, 0.2, 0.4, 0.8, 0.7, 0.2, 0.1]
avg     = [25.0, 15.3, 13.0,  9.5,  8.7, 5.6, 4.7, 4.4, 3.0, 3.0, 2.7, 1.7, 1.6, 1.6, 0.2, 0.1]

# Sort by average importance (descending)
order = np.argsort(avg)[::-1]
features_sorted  = [features[i]  for i in order]
rf_sorted        = [rf_mdi[i]    for i in order]
xgb_sorted       = [xgb_shap[i] for i in order]

# Label map — cleaner names for display
label_map = {
    'bb_x_gap':                  'bb_x_gap  (eligibility × violation)',
    'product_violation_rate':    'product_violation_rate  ★ historical',
    'log_aip':                   'log_aip  (unit price)',
    'price_to_threshold':        'price_to_threshold  (500 SEK gap)',
    'pack_price':                'pack_price  (AIP × B-pack)',
    'bb_rule_flag':              'bb_rule_flag  (rule trigger)',
    'order_value':               'order_value',
    'BPack':                     'BPack  (pack size)',
    'pharm_prod_hist_penalties': 'pharm_prod_hist_penalties  ★ historical',
    'qty_gap_norm':              'qty_gap_norm  (quantity gap)',
    'log_order_val':             'log_order_val',
    'log_bpack':                 'log_bpack',
    'ratio':                     'ratio  (Qty / B-pack)',
    'OrderedQty':                'OrderedQty',
    'BB_derived':                'BB_derived',
    'upcoming_bpack_signal':     'upcoming_bpack_signal  ★ historical',
}
labels = [label_map[f] for f in features_sorted]

# Plot
fig, ax = plt.subplots(figsize=(11, 7))
y = np.arange(len(features_sorted))
h = 0.35

bars_rf  = ax.barh(y + h/2, rf_sorted,  h, label='RF MDI %',       color='#1F3864', alpha=0.90)
bars_xgb = ax.barh(y - h/2, xgb_sorted, h, label='XGB SHAP %',     color='#2F75B6', alpha=0.90)

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Importance (%)', fontsize=11)
ax.set_title(
    'Figure 4.2. Feature Importance — RF MDI and XGB SHAP (F16 model, March 2026 test)',
    fontsize=11, fontweight='bold', pad=14
)
ax.legend(fontsize=10, loc='lower right')
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlim(0, 40)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle='--', alpha=0.4)

# Annotation — group the three historical features
ax.annotate('★ = historical feature\n(product/pharmacy prior-period aggregates)',
            xy=(22, 14.5), fontsize=8, color='#555555',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#F0F4FA', edgecolor='#CCCCCC'))

plt.tight_layout()
out = r's:\THESIS\figures\fig42_feature_importance.png'
plt.savefig(out, dpi=180, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
