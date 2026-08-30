import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('figures', exist_ok=True)
df = pd.read_csv('results/results.csv')

aug = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'augmented')]
clean = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'clean')]

# Add seen/unseen labels
seen_conds = ['S0', 'S1', 'S2', 'S3']
unseen_conds = ['S4', 'S5', 'S6', 'S7']

def get_group(c):
    if c in seen_conds: return 'Seen (S0-S3)'
    if c in unseen_conds: return 'Unseen (S4-S7)'
    return 'Unknown'
    
aug = aug.copy()
aug['group'] = aug['condition'].apply(get_group)

# 1. Per-model table (Summary)
# Aggregate by seed and realisation
models = aug.groupby(['seed', 'disturbance_realisation']).apply(
    lambda x: pd.Series({
        'seen_mean_f1': x[x['group'] == 'Seen (S0-S3)']['f1'].mean(),
        'unseen_mean_f1': x[x['group'] == 'Unseen (S4-S7)']['f1'].mean(),
    })
).reset_index()
models['unseen_minus_seen_f1'] = models['unseen_mean_f1'] - models['seen_mean_f1']

print("=== 1. Per-Model Table ===")
print(models.to_string(index=False))

# 2. Mean ± SD across all augmented models
print("\n=== 2. Mean ± SD Across All Augmented Models ===")
print(f"Seen F1: {models['seen_mean_f1'].mean():.4f} ± {models['seen_mean_f1'].std():.4f}")
print(f"Unseen F1: {models['unseen_mean_f1'].mean():.4f} ± {models['unseen_mean_f1'].std():.4f}")
print(f"Difference (Unseen - Seen): {models['unseen_minus_seen_f1'].mean():.4f} ± {models['unseen_minus_seen_f1'].std():.4f}")

# 3. Seen-condition aggregate
seen_agg = aug[aug['group'] == 'Seen (S0-S3)'].groupby('condition')['f1'].agg(['mean', 'std']).reset_index()
print("\n=== 3. Seen-condition aggregate ===")
print(seen_agg.to_string(index=False))

# 4. Unseen-combination aggregate
unseen_agg = aug[aug['group'] == 'Unseen (S4-S7)'].groupby('condition')['f1'].agg(['mean', 'std']).reset_index()
print("\n=== 4. Unseen-combination aggregate ===")
print(unseen_agg.to_string(index=False))

# 5. Distribution of S0 performance
s0_f1 = aug[aug['condition'] == 'S0']['f1']
print(f"\n=== 5. Distribution of S0 performance ===")
print(f"S0 F1: {s0_f1.mean():.4f} ± {s0_f1.std():.4f}")

# 6. Distribution of S4-S7 performance
s4_7_f1 = aug[aug['group'] == 'Unseen (S4-S7)']['f1']
print(f"\n=== 6. Distribution of S4-S7 performance ===")
print(f"S4-S7 F1: {s4_7_f1.mean():.4f} ± {s4_7_f1.std():.4f}")

# 7. Clean-vs-augmented comparison
print("\n=== 7. Clean-vs-augmented comparison (on S0) ===")
clean_s0 = clean[clean['condition'] == 'S0']['f1']
print(f"Clean S0 F1: {clean_s0.mean():.4f} ± {clean_s0.std():.4f}")
print(f"Augmented S0 F1: {s0_f1.mean():.4f} ± {s0_f1.std():.4f}")

# 8. results.csv integrity report
total_rows = len(aug)
unique_experiments = aug[['seed', 'disturbance_realisation', 'condition']].drop_duplicates().shape[0]
print("\n=== 8. results.csv integrity report ===")
print(f"Total augmented evaluation rows: {total_rows}")
print(f"Unique evaluation conditions across models: {unique_experiments} (Expected: 240 = 30 models * 8 conditions)")
if total_rows == 240 and total_rows == unique_experiments:
    print("Integrity: PASS (No duplicates, complete dataset)")
else:
    print("Integrity: FAIL")

# Generate figures
plt.figure(figsize=(8, 6))
sns.boxplot(x='group', y='f1', data=aug)
plt.title('Augmented Model Performance: Seen vs Unseen Conditions')
plt.ylabel('F1 Score')
plt.xlabel('Condition Group')
plt.savefig('figures/augmented_seen_vs_unseen.png')
plt.close()

# Clean vs Augmented on Fridge
clean_s0_df = clean[clean['condition'] == 'S0'].copy()
clean_s0_df['Model Type'] = 'Clean Baseline'
aug_s0_df = aug[aug['condition'] == 'S0'].copy()
aug_s0_df['Model Type'] = 'Augmented'

combined = pd.concat([clean_s0_df, aug_s0_df])
plt.figure(figsize=(8, 6))
sns.boxplot(x='Model Type', y='f1', data=combined)
plt.title('Clean vs Augmented Performance on S0 (Fridge)')
plt.ylabel('S0 F1 Score')
plt.savefig('figures/clean_vs_augmented_fridge.png')
plt.close()
