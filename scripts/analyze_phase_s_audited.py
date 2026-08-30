import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import json
import warnings
warnings.filterwarnings("ignore")

os.makedirs('results/tables', exist_ok=True)
os.makedirs('figures/final', exist_ok=True)
os.makedirs('docs', exist_ok=True)

df = pd.read_csv('results/results.csv')
fridge = df[df['appliance'] == 'fridge'].copy()

real_col = 'physical_data_realisation' if 'physical_data_realisation' in fridge.columns else ('requested_evaluation_realisation' if 'requested_evaluation_realisation' in fridge.columns else 'disturbance_realisation')

# 1. ISSUE 1 & 3 & 4 - S0 CANONICAL HANDLING AND REPLICATION STRUCTURE
# Deduplicate S0 for inferential analysis so it's not treated as 30 independent observations
s0_records = fridge[fridge['condition'] == 'S0'].copy()
# Keep exactly 1 physical record per seed per training mode
fridge_s0_canonical = s0_records.drop_duplicates(subset=['training_mode', 'seed', 'condition'])
fridge_disturbed = fridge[fridge['condition'] != 'S0'].copy()

fridge_canonical = pd.concat([fridge_s0_canonical, fridge_disturbed], ignore_index=True)

# Factorial encoding
def map_cond(row):
    cond = row['condition']
    pv = 1 if cond in ['S1', 'S4', 'S5', 'S7'] else 0
    ev = 1 if cond in ['S2', 'S4', 'S6', 'S7'] else 0
    v = 1 if cond in ['S3', 'S5', 'S6', 'S7'] else 0
    return pd.Series([pv, ev, v])

fridge_canonical[['PV', 'EV', 'V']] = fridge_canonical.apply(map_cond, axis=1)

clean_canonical = fridge_canonical[fridge_canonical['training_mode'] == 'clean'].copy()

# Audit numbers
audit = {
    'physical_s0_datasets_expected': 1,
    'logical_s0_evaluations': len(s0_records[s0_records['training_mode'] == 'clean']),
    'unique_s0_f1_values': s0_records[s0_records['training_mode'] == 'clean']['f1'].nunique(),
    'clean_evaluation_rows': len(fridge[fridge['training_mode'] == 'clean']),
    'clean_canonical_rows': len(clean_canonical)
}

# 2. DEGRADATION SCALE & CELL MEANS (ISSUE 2, 5, 6, 7)
# Calculate cell means directly
metrics = ['f1', 'mae', 'energy_accuracy']
directions = {'f1': 1, 'mae': -1, 'energy_accuracy': 1} # 1 = higher is better

cell_means = clean_canonical.groupby('condition')[metrics].mean()
cell_se = clean_canonical.groupby('condition')[metrics].sem()

# Degradation cell means (D_c)
# If higher is better (F1, EA): D_c = S0 - c (so D_c > 0 is degradation)
# If lower is better (MAE): D_c = c - S0 (so D_c > 0 is degradation)
D_means = {}
for m in metrics:
    sign = directions[m]
    D_means[m] = {}
    for cond in ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']:
        if sign == 1:
            D_means[m][cond] = cell_means.loc['S0', m] - cell_means.loc[cond, m]
        else:
            D_means[m][cond] = cell_means.loc[cond, m] - cell_means.loc['S0', m]

interaction_estimates = []

# Fit OLS models with cluster robust SE to get exact p-values for interactions
# F1 ~ PV*EV*V + C(seed)
pvals = []
hypotheses = []

results_list = []
for m in metrics:
    sign = directions[m]
    # To model degradation directly and get correct interaction signs:
    # We will transform the metric so that an increase in transformed metric = increase in degradation
    if sign == 1:
        clean_canonical[f'{m}_deg_scale'] = -clean_canonical[m]
    else:
        clean_canonical[f'{m}_deg_scale'] = clean_canonical[m]
        
    formula = f"{m}_deg_scale ~ PV * EV * V + C(seed)"
    # We use cluster robust SE grouped by physical_data_realisation (or disturbance_realisation)
    # S0 has real=0. S1-S7 have real=0-9. 
    model = smf.ols(formula, data=clean_canonical)
    res = model.fit(cov_type='cluster', cov_kwds={'groups': clean_canonical[real_col]})
    
    # Cell mean contrasts for I
    I_PV_EV = D_means[m]['S4'] - D_means[m]['S1'] - D_means[m]['S2']
    I_PV_V = D_means[m]['S5'] - D_means[m]['S1'] - D_means[m]['S3']
    I_EV_V = D_means[m]['S6'] - D_means[m]['S2'] - D_means[m]['S3']
    I_PV_EV_V = D_means[m]['S7'] - D_means[m]['S4'] - D_means[m]['S5'] - D_means[m]['S6'] + D_means[m]['S1'] + D_means[m]['S2'] + D_means[m]['S3']
    
    # Model coefficients
    coef_PV_EV = res.params['PV:EV']
    coef_PV_V = res.params['PV:V']
    coef_EV_V = res.params['EV:V']
    coef_PV_EV_V = res.params['PV:EV:V']
    
    for interaction, cell_val, term in [('PVxEV', I_PV_EV, 'PV:EV'), 
                                        ('PVxV', I_PV_V, 'PV:V'), 
                                        ('EVxV', I_EV_V, 'EV:V'), 
                                        ('PVxEVxV', I_PV_EV_V, 'PV:EV:V')]:
        pvals.append(res.pvalues[term])
        hypotheses.append((m, interaction))
        
        ci_low = res.conf_int().loc[term, 0]
        ci_high = res.conf_int().loc[term, 1]
        se = res.bse[term]
        
        results_list.append({
            'Metric': m,
            'Interaction': interaction,
            'Cell_Mean_Contrast': cell_val,
            'Model_Coefficient': res.params[term],
            'SE': se,
            'CI_Lower': ci_low,
            'CI_Upper': ci_high,
            'P_Value_Raw': res.pvalues[term]
        })

# 8. MULTIPLE TESTING
# Apply Benjamini-Hochberg FDR correction across all interaction hypotheses
rejected, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')
for i, hyp in enumerate(hypotheses):
    results_list[i]['P_Value_FDR'] = pvals_corrected[i]
    results_list[i]['Significant_FDR'] = rejected[i]

int_df = pd.DataFrame(results_list)
int_df.to_csv('results/factorial_effects_audited.csv', index=False)

# 9. ADDITIVE EXPECTATION
additivity = []
for m in metrics:
    D = D_means[m]
    additivity.append({'Metric': m, 'Combination': 'PV+EV', 'Expected': D['S1'] + D['S2'], 'Observed': D['S4'], 'Interaction': D['S4'] - (D['S1'] + D['S2'])})
    additivity.append({'Metric': m, 'Combination': 'PV+Voltage', 'Expected': D['S1'] + D['S3'], 'Observed': D['S5'], 'Interaction': D['S5'] - (D['S1'] + D['S3'])})
    additivity.append({'Metric': m, 'Combination': 'EV+Voltage', 'Expected': D['S2'] + D['S3'], 'Observed': D['S6'], 'Interaction': D['S6'] - (D['S2'] + D['S3'])})
    additivity.append({'Metric': m, 'Combination': 'PV+EV+Voltage', 'Expected': D['S1'] + D['S2'] + D['S3'], 'Observed': D['S7'], 'Interaction': D['S7'] - (D['S1'] + D['S2'] + D['S3'])})

additivity_df = pd.DataFrame(additivity)
additivity_df.to_csv('results/tables/Table_3_Additivity.csv', index=False)

# 10. AUGMENTATION ANALYSIS
aug_canonical = fridge_canonical[fridge_canonical['training_mode'] == 'augmented'].copy()

def get_stats(df_sub, conds, metric='f1'):
    subset = df_sub[df_sub['condition'].isin(conds)]
    return subset[metric].mean(), subset[metric].std()

clean_seen_m, clean_seen_sd = get_stats(clean_canonical, ['S0', 'S1', 'S2', 'S3'])
clean_unseen_m, clean_unseen_sd = get_stats(clean_canonical, ['S4', 'S5', 'S6', 'S7'])
aug_seen_m, aug_seen_sd = get_stats(aug_canonical, ['S0', 'S1', 'S2', 'S3'])
aug_unseen_m, aug_unseen_sd = get_stats(aug_canonical, ['S4', 'S5', 'S6', 'S7'])

aug_summary = pd.DataFrame({
    'Metric': ['Seen (S0-S3)', 'Unseen Combinations (S4-S7)', 'Generalisation Gap (Unseen - Seen)'],
    'Clean F1': [f"{clean_seen_m:.4f} ± {clean_seen_sd:.4f}", f"{clean_unseen_m:.4f} ± {clean_unseen_sd:.4f}", f"{(clean_unseen_m - clean_seen_m):.4f}"],
    'Augmented F1': [f"{aug_seen_m:.4f} ± {aug_seen_sd:.4f}", f"{aug_unseen_m:.4f} ± {aug_unseen_sd:.4f}", f"{(aug_unseen_m - aug_seen_m):.4f}"]
})
aug_summary.to_csv('results/model_comparison.csv', index=False)

# 11. FIGURES
D_f1 = pd.DataFrame({'condition': list(D_means['f1'].keys()), 'D_f1': list(D_means['f1'].values())})
plt.figure(figsize=(10,6))
sns.barplot(data=D_f1, x='condition', y='D_f1', order=['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'])
plt.title('Clean Baseline Degradation (Delta F1)')
plt.ylabel(r'$D_c = F1_{S0} - F1_c$ (Higher = Worse)')
plt.savefig('figures/final/1_clean_degradation_audited.png')
plt.close()

fig, ax = plt.subplots(figsize=(8,6))
labels = ['PV (S1)', 'EV (S2)', 'Voltage (S3)']
values = [D_means['f1']['S1'], D_means['f1']['S2'], D_means['f1']['S3']]
sns.barplot(x=labels, y=values, ax=ax)
ax.set_title('Main Effects (F1 Degradation)')
plt.savefig('figures/final/2_main_effects_audited.png')
plt.close()

fig, ax = plt.subplots(figsize=(10,6))
add_f1 = additivity_df[additivity_df['Metric'] == 'f1']
x = np.arange(len(add_f1))
width = 0.35
ax.bar(x - width/2, add_f1['Expected'], width, label='Expected (Additive)')
ax.bar(x + width/2, add_f1['Observed'], width, label='Observed')
ax.set_xticks(x)
ax.set_xticklabels(add_f1['Combination'])
ax.legend()
ax.set_title('Expected vs Observed Degradation (F1)')
plt.savefig('figures/final/3_interaction_effects_audited.png')
plt.close()

plt.figure(figsize=(12,6))
sns.barplot(data=fridge_canonical, x='condition', y='f1', hue='training_mode', order=['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'])
plt.title('Clean vs Augmented Performance (F1)')
plt.savefig('figures/final/5_clean_vs_augmented_audited.png')
plt.close()

# Markdown Output
with open('docs/statistical_model_audit.md', 'w') as f:
    f.write("# Statistical Model Audit\n\n")
    f.write("## 1. S0 Canonical Handling\n")
    f.write(f"- Physical S0 datasets expected: {audit['physical_s0_datasets_expected']}\n")
    f.write(f"- Logical S0 evaluations: {audit['logical_s0_evaluations']}\n")
    f.write(f"- Unique S0 metric values (Seed 1-3): {audit['unique_s0_f1_values']}\n")
    f.write("S0 was deduplicated to 3 canonical records for inferential analysis, preventing artificial narrowing of confidence intervals via pseudoreplication.\n\n")
    
    f.write("## 2. Experimental Unit & Random Structure\n")
    f.write("- **Experimental Unit**: The logical evaluation record for each specific condition and physical data realisation.\n")
    f.write("- **Fixed Effects**: PV, EV, Voltage, and their interactions, plus `model_seed` treated as a fixed categorical block (since it only has 3 levels, a random intercept is unstable).\n")
    f.write("- **Clustering**: Uncertainty (Standard Errors and Confidence Intervals) is estimated using Cluster-Robust Standard Errors grouped by `disturbance_realisation`. This appropriately handles the correlation structure of models evaluated on the same physical underlying realisations.\n\n")
    
    f.write("## 3. Degradation & Additivity (F1 Metric)\n")
    for _, row in add_f1.iterrows():
        f.write(f"- **{row['Combination']}**: Expected $D_c = {row['Expected']:.4f}$, Observed $D_c = {row['Observed']:.4f}$, Interaction $I = {row['Interaction']:.4f}$.\n")
    
    f.write("\n## 4. Interaction Significance (F1)\n")
    f1_ints = int_df[int_df['Metric'] == 'f1']
    for _, row in f1_ints.iterrows():
        sig = "Significant" if row['Significant_FDR'] else "Not Significant"
        f.write(f"- **{row['Interaction']}**: $I = {row['Model_Coefficient']:.4f}$ (95% CI: [{row['CI_Lower']:.4f}, {row['CI_Upper']:.4f}]), p_FDR = {row['P_Value_FDR']:.4f} ({sig})\n")
    
    f.write("\n## 5. Multiple Testing\n")
    f.write("Benjamini-Hochberg FDR correction was applied across all 12 interaction hypotheses (4 interactions x 3 metrics) to adjust raw p-values.\n")

import shutil
total, used, free = shutil.disk_usage("/")
free_gb = free / (2**30)

audit_dict = {
    'S0_audit': audit,
    'additivity_f1': add_f1.to_dict('records'),
    'interactions_f1': f1_ints.to_dict('records'),
    'disk_free_gb': round(free_gb, 2)
}

with open('results/statistical_model_audit.json', 'w') as f:
    json.dump(audit_dict, f, indent=4)

print("AUDIT SCRIPT COMPLETE")
