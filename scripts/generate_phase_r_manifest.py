import pandas as pd
import os

# Clean Baselines
clean_seeds = [1, 2, 3]
conditions = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
realisations = range(10)
dist_seeds = range(42, 52)

manifest = []

# 1. Clean Baselines
for m_seed in clean_seeds:
    model_id = f"clean_seed{m_seed}"
    for real_idx, d_seed in zip(realisations, dist_seeds):
        for cond in conditions:
            manifest.append({
                'model_id': model_id,
                'model_seed': m_seed,
                'training_mode': 'clean',
                'training_conditions': 'clean_only',
                'training_realisation': 'none',
                'disturbance_seed': d_seed,
                'evaluation_condition': cond,
                'evaluation_realisation': real_idx,
                'checkpoint_path': f"checkpoints/fridge_seed{m_seed}_clean_best.pt",
                'is_training_run': False
            })

# 2. Augmented Models
# We train 3 seeds for each of the 10 realisations = 30 models
aug_model_seeds = [1, 2, 3] 

for m_seed in aug_model_seeds:
    for real_idx, d_seed in zip(realisations, dist_seeds):
        model_id = f"aug_seed{m_seed}_real{real_idx}"
        
        # Training record
        manifest.append({
            'model_id': model_id,
            'model_seed': m_seed,
            'training_mode': 'augmented',
            'training_conditions': 'S0+S1+S2+S3',
            'training_realisation': real_idx,
            'disturbance_seed': d_seed,
            'evaluation_condition': 'TRAINING',
            'evaluation_realisation': real_idx,
            'checkpoint_path': f"checkpoints/fridge_aug_seed{m_seed}_real{real_idx}_best.pt",
            'is_training_run': True
        })
        
        # Evaluations for this augmented model
        # We evaluate it on its own realisation for S0-S7
        for cond in conditions:
            manifest.append({
                'model_id': model_id,
                'model_seed': m_seed,
                'training_mode': 'augmented',
                'training_conditions': 'S0+S1+S2+S3',
                'training_realisation': real_idx,
                'disturbance_seed': d_seed,
                'evaluation_condition': cond,
                'evaluation_realisation': real_idx,
                'checkpoint_path': f"checkpoints/fridge_aug_seed{m_seed}_real{real_idx}_best.pt",
                'is_training_run': False
            })

os.makedirs('results', exist_ok=True)
df = pd.DataFrame(manifest)
df.to_csv('results/phase_r_manifest.csv', index=False)

print(f"Total rows: {len(df)}")
print(f"Total training runs: {len(df[df['is_training_run'] == True])}")
print(f"Total evaluation runs: {len(df[df['is_training_run'] == False])}")
