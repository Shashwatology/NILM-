import pandas as pd
df = pd.read_csv('results/results.csv')

aug_df = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'augmented') & (df['disturbance_realisation'] == 0) & (df['seed'] == 1)]

print(f"Total rows found: {len(aug_df)}")

for cond in ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']:
    row = aug_df[aug_df['condition'] == cond]
    if not row.empty:
        r = row.iloc[0]
        print(f"{cond}: F1={r['f1']:.4f}, Energy_Acc={r['energy_accuracy']:.4f}, MAE={r['mae']:.2f}")

seen = aug_df[aug_df['condition'].isin(['S0', 'S1', 'S2', 'S3'])]
unseen = aug_df[aug_df['condition'].isin(['S4', 'S5', 'S6', 'S7'])]
print(f"Seen-condition mean F1: {seen['f1'].mean():.4f}")
print(f"Unseen-condition mean F1: {unseen['f1'].mean():.4f}")
