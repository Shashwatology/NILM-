import os
import subprocess
import pandas as pd

conditions = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
for cond in conditions:
    if cond == 'S0':
        continue # Already evaluated S0
    cmd = [
        '.venv/Scripts/python.exe', 'evaluate.py',
        '--checkpoint', 'checkpoints/fridge_seed1_augmented_best.pt',
        '--data-dir', 'data/disturbed',
        '--on-threshold', '50',
        '--condition', cond,
        '--disturbance-realisation', '0',
        '--training-mode', 'augmented'
    ]
    subprocess.run(cmd, check=True)

df = pd.read_csv('results/results.csv')
augmented_rows = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'augmented') & (df['disturbance_realisation'] == 0) & (df['seed'] == 1)]
print(augmented_rows[['condition', 'f1', 'mae', 'energy_accuracy']])
