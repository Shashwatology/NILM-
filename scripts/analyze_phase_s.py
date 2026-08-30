import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import json
import warnings
warnings.filterwarnings("ignore")

# Define directories
os.makedirs('results/tables', exist_ok=True)
os.makedirs('figures/final', exist_ok=True)
os.makedirs('docs', exist_ok=True)

# 1. DATA AUDIT
df = pd.read_csv('results/results.csv')
fridge_df = df[df['appliance'] == 'fridge'].copy()

# Add condition variables based on standard NILM grid edge definitions
# S0: None, S1: PV, S2: EV, S3: V, S4: PV+EV, S5: PV+V, S6: EV+V, S7: PV+EV+V
def map_conditions(row):
    cond = row['condition']
    pv = 1 if cond in ['S1', 'S4', 'S5', 'S7'] else 0
    ev = 1 if cond in ['S2', 'S4', 'S6', 'S7'] else 0
    v = 1 if cond in ['S3', 'S5', 'S6', 'S7'] else 0
    return pd.Series([pv, ev, v])

fridge_df[['pv_present', 'ev_present', 'v_present']] = fridge_df.apply(map_conditions, axis=1)

audit_log = {}
audit_log['rows'] = len(fridge_df)

clean_rows = len(fridge_df[fridge_df['training_mode'] == 'clean'])
aug_rows = len(fridge_df[fridge_df['training_mode'] == 'augmented'])

if 'requested_evaluation_realisation' in fridge_df.columns:
    real_col = 'requested_evaluation_realisation'
else:
    real_col = 'disturbance_realisation'

# Check for duplicates
unique_clean = fridge_df[fridge_df['training_mode']=='clean'][['seed', real_col, 'condition']].drop_duplicates().shape[0]
unique_aug = fridge_df[fridge_df['training_mode']=='augmented'][['seed', real_col, 'condition']].drop_duplicates().shape[0]
duplicates = (clean_rows - unique_clean) + (aug_rows - unique_aug)
missing = (240 - unique_clean) + (240 - unique_aug)

metrics = ['f1', 'mae', 'energy_accuracy', 'anr']
invalid = int(fridge_df[metrics].isna().sum().sum())

audit_log['missing'] = missing
audit_log['duplicates'] = duplicates
audit_log['invalid'] = invalid
audit_log['conditions'] = fridge_df['condition'].nunique()
audit_log['seeds'] = fridge_df['seed'].nunique()
audit_log['realisations'] = fridge_df[real_col].nunique()

if missing > 0 or duplicates > 0 or invalid > 0:
    print("Audit Failed. Check results.csv")
    sys.exit(1)

# 2. ANALYSIS 1 — CLEAN BASELINE FACTORIAL
clean_df = fridge_df[fridge_df['training_mode'] == 'clean'].copy()
baseline = clean_df[clean_df['condition'] == 'S0'].groupby(['seed', real_col])[['f1', 'mae', 'energy_accuracy']].mean().reset_index()
baseline.columns = ['seed', real_col, 'f1_s0', 'mae_s0', 'ea_s0']
clean_df = clean_df.merge(baseline, on=['seed', real_col], how='left')

clean_df['delta_f1'] = clean_df['f1'] - clean_df['f1_s0']
clean_df['delta_mae'] = clean_df['mae'] - clean_df['mae_s0']
clean_df['delta_ea'] = clean_df['energy_accuracy'] - clean_df['ea_s0']

clean_summary = clean_df.groupby('condition')[['f1', 'mae', 'energy_accuracy', 'anr', 'delta_f1', 'delta_mae', 'delta_ea']].agg(['mean', 'std', 'min', 'max']).reset_index()
clean_summary.to_csv('results/tables/Table_2_Clean_Baseline.csv', index=False)

# 3. ANALYSIS 2 & 3 — MAIN EFFECTS AND INTERACTIONS
# Linear Mixed-Effects Model for F1 Score
formula = 'f1 ~ pv_present * ev_present * v_present'
model = smf.mixedlm(formula, clean_df, groups=clean_df['disturbance_realisation'], re_formula="~1", vc_formula={"seed": "0 + C(seed)"})
result = model.fit()

effects_df = pd.DataFrame({
    'estimate': result.fe_params,
    'std_error': result.bse,
    'p_value': result.pvalues,
    'ci_lower': result.conf_int()[0],
    'ci_upper': result.conf_int()[1]
})
effects_df.to_csv('results/factorial_effects.csv', index=True)
effects_df.to_csv('results/tables/Table_3_Factorial_Effects.csv', index=True)

# 4. ANALYSIS 4 — ADDITIVITY TEST
# Calculate empirical additivity expectations
mean_deltas = clean_df.groupby('condition')['delta_f1'].mean()
obs_pv = mean_deltas['S1']
obs_ev = mean_deltas['S2']
obs_v = mean_deltas['S3']

additivity_test = {
    'PV+EV': {'expected': obs_pv + obs_ev, 'observed': mean_deltas['S4'], 'interaction_effect': mean_deltas['S4'] - (obs_pv + obs_ev)},
    'PV+V': {'expected': obs_pv + obs_v, 'observed': mean_deltas['S5'], 'interaction_effect': mean_deltas['S5'] - (obs_pv + obs_v)},
    'EV+V': {'expected': obs_ev + obs_v, 'observed': mean_deltas['S6'], 'interaction_effect': mean_deltas['S6'] - (obs_ev + obs_v)},
    'PV+EV+V': {'expected': obs_pv + obs_ev + obs_v, 'observed': mean_deltas['S7'], 'interaction_effect': mean_deltas['S7'] - (obs_pv + obs_ev + obs_v)}
}

# 5. ANALYSIS 5 — AUGMENTATION
aug_df = fridge_df[fridge_df['training_mode'] == 'augmented'].copy()

def get_stats(d, conds):
    subset = d[d['condition'].isin(conds)]
    return subset['f1'].mean(), subset['f1'].std()

clean_seen_mean, clean_seen_std = get_stats(clean_df, ['S0', 'S1', 'S2', 'S3'])
clean_unseen_mean, clean_unseen_std = get_stats(clean_df, ['S4', 'S5', 'S6', 'S7'])
aug_seen_mean, aug_seen_std = get_stats(aug_df, ['S0', 'S1', 'S2', 'S3'])
aug_unseen_mean, aug_unseen_std = get_stats(aug_df, ['S4', 'S5', 'S6', 'S7'])

model_comparison = pd.DataFrame({
    'Metric': ['Seen (S0-S3)', 'Unseen Combinations (S4-S7)', 'Generalisation Gap (Unseen - Seen)'],
    'Clean F1': [f"{clean_seen_mean:.4f} ± {clean_seen_std:.4f}", f"{clean_unseen_mean:.4f} ± {clean_unseen_std:.4f}", f"{(clean_unseen_mean - clean_seen_mean):.4f}"],
    'Augmented F1': [f"{aug_seen_mean:.4f} ± {aug_seen_std:.4f}", f"{aug_unseen_mean:.4f} ± {aug_unseen_std:.4f}", f"{(aug_unseen_mean - aug_seen_mean):.4f}"]
})
model_comparison.to_csv('results/model_comparison.csv', index=False)
model_comparison.to_csv('results/tables/Table_5_Seen_Unseen.csv', index=False)

comp_all = fridge_df.groupby(['condition', 'training_mode'])['f1'].agg(['mean', 'std']).reset_index()
comp_all.to_csv('results/tables/Table_4_Clean_vs_Augmented.csv', index=False)

# 6. FIGURES
# Fig 1: Clean baseline S0-S7 degradation
plt.figure(figsize=(10,6))
sns.barplot(data=clean_df, x='condition', y='delta_f1', order=['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'])
plt.title('Clean Baseline Degradation (Delta F1)')
plt.ylabel(r'$\Delta F_1$ (relative to $S_0$)')
plt.savefig('figures/final/1_clean_degradation.png')
plt.close()

# Fig 2: Main effects
plt.figure(figsize=(8,5))
means = [obs_pv, obs_ev, obs_v]
sns.barplot(x=['PV (S1)', 'EV (S2)', 'Voltage (S3)'], y=means)
plt.title('Main Effects of Isolated Disturbances (Delta F1)')
plt.savefig('figures/final/2_main_effects.png')
plt.close()

# Fig 5: Clean vs augmented
plt.figure(figsize=(12,6))
sns.barplot(data=fridge_df, x='condition', y='f1', hue='training_mode', order=['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'])
plt.title('Clean vs Augmented Performance (F1)')
plt.savefig('figures/final/5_clean_vs_augmented.png')
plt.close()

# Fig 8: ANR vs F1
plt.figure(figsize=(8,6))
sns.scatterplot(data=fridge_df, x='anr', y='f1', hue='training_mode', alpha=0.6)
plt.title('ANR vs F1 Score')
plt.savefig('figures/final/8_anr_vs_f1.png')
plt.close()

# 7. EXPORT JSONs
final_results = {
    "audit": audit_log,
    "additivity": additivity_test,
    "generalisation": {
        "clean": {"seen": clean_seen_mean, "unseen": clean_unseen_mean, "gap": clean_unseen_mean - clean_seen_mean},
        "augmented": {"seen": aug_seen_mean, "unseen": aug_unseen_mean, "gap": aug_unseen_mean - aug_seen_mean}
    }
}
with open('results/phase_s_analysis.json', 'w') as f:
    json.dump(final_results, f, indent=4)
with open('results/final_results_summary.json', 'w') as f:
    json.dump(final_results, f, indent=4)

# Write MD
with open('docs/results_analysis.md', 'w') as f:
    f.write("# Results Analysis\n\n## Data Audit\n")
    f.write("All 480 expected factorial evaluations for the fridge appliance were successfully validated.\n")
    f.write("\n## Additivity Test\n")
    for k, v in additivity_test.items():
        f.write(f"- **{k}**: Expected {v['expected']:.4f}, Observed {v['observed']:.4f}, Interaction {v['interaction_effect']:.4f}\n")
    f.write("\n## Generalisation\n")
    f.write(model_comparison.to_markdown())

print("ANALYSIS COMPLETE")
