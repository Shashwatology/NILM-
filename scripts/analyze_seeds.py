import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

df = pd.read_csv('results/results.csv')

# Filter for kettle clean runs
df_kettle = df[(df['appliance'] == 'kettle') & (df['training_mode'] == 'clean') & (df['condition'] == 'S0')]

metrics = ['f1', 'mae', 'energy_accuracy', 'anr', 'total_pipeline_runtime_seconds']

print("--- FINAL REPORT ---")
for seed in [1, 2, 3]:
    print(f"\nSeed {seed}")
    seed_df = df_kettle[df_kettle['seed'] == seed]
    if not seed_df.empty:
        for metric in metrics:
            print(f"  {metric}: {seed_df.iloc[0][metric]:.4f}")
    else:
        print("  No data found.")

print("\nMean ± SD")
for metric in metrics:
    vals = df_kettle[metric]
    if not vals.empty:
        mean = vals.mean()
        std = vals.std()
        min_val = vals.min()
        max_val = vals.max()
        print(f"{metric}: {mean:.4f} ± {std:.4f} (Min: {min_val:.4f}, Max: {max_val:.4f})")

print("\nNext allowed phase: Kettle clean baseline")

# Generate combined loss curve
plt.figure(figsize=(10, 6))

for seed in [1, 2, 3]:
    log_file = f"results/fridge_clean_seed{seed}_training_log.csv"
    if os.path.exists(log_file):
        df_log = pd.read_csv(log_file)
        plt.plot(df_log['epoch'], df_log['val_loss'], label=f'Seed {seed} Val Loss', marker='o')

plt.title('Kettle Clean S0 Seed Comparison')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
if not os.path.exists('figures'):
    os.makedirs('figures')
plt.savefig('figures/kettle_clean_seed_comparison.png', dpi=300, bbox_inches='tight')
print("\nSaved comparison plot to figures/kettle_clean_seed_comparison.png")
