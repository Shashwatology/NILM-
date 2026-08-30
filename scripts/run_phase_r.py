import os
import sys
import subprocess
import pandas as pd
import numpy as np

def run_cmd(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    seeds = [1, 2, 3]
    realisations = list(range(10))
    conditions = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
    
    results_file = 'results/results.csv'
    completed_evals = set()
    
    if os.path.exists(results_file):
        df = pd.read_csv(results_file)
        df = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'augmented')]
        for _, row in df.iterrows():
            seed = int(row['seed'])
            if 'requested_evaluation_realisation' in df.columns:
                real = int(row['requested_evaluation_realisation'])
            else:
                real = int(row.get('disturbance_realisation', -1))
            cond = row['condition']
            completed_evals.add((seed, real, cond))

    for seed in seeds:
        for real in realisations:
            if seed == 1 and real == 0:
                print("Skipping pilot (seed 1, real 0)")
                continue
                
            ckpt = f"checkpoints/fridge_seed{seed}_augmented_best.pt"
            
            evals_done = sum(1 for c in conditions if (seed, real, c) in completed_evals)
            
            if evals_done == len(conditions):
                print(f"Skipping fully evaluated model (seed {seed}, real {real})")
                continue
                
            if not os.path.exists(ckpt):
                print(f"Training model (seed {seed}, real {real})")
                train_cmd = [
                    sys.executable, 'train.py',
                    '--appliance', 'fridge',
                    '--training-mode', 'augmented',
                    '--realisation', str(real),
                    '--seed', str(seed)
                ]
                run_cmd(train_cmd)
            else:
                print(f"Model checkpoint exists for (seed {seed}, real {real}), skipping training.")
                
            for cond in conditions:
                if (seed, real, cond) in completed_evals:
                    print(f"Evaluation (seed {seed}, real {real}, {cond}) already completed, skipping.")
                    continue
                
                print(f"Evaluating (seed {seed}, real {real}, {cond})")
                eval_cmd = [
                    sys.executable, 'evaluate.py',
                    '--checkpoint', ckpt,
                    '--data-dir', 'data/disturbed',
                    '--on-threshold', '50',
                    '--condition', cond,
                    '--disturbance-realisation', str(real),
                    '--training-mode', 'augmented'
                ]
                run_cmd(eval_cmd)

    print("All training and evaluations completed.")

if __name__ == "__main__":
    main()
