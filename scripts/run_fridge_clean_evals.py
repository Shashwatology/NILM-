import os
import sys
import subprocess
import pandas as pd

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
        df_clean = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'clean')]
        for _, row in df_clean.iterrows():
            seed = int(row['seed'])
            if 'requested_evaluation_realisation' in df.columns:
                real = int(row['requested_evaluation_realisation'])
            else:
                real = int(row.get('disturbance_realisation', -1))
            cond = row['condition']
            completed_evals.add((seed, real, cond))

    for seed in seeds:
        ckpt = f"checkpoints/fridge_seed{seed}_clean_best.pt"
        if not os.path.exists(ckpt):
            print(f"Checkpoint not found for seed {seed}: {ckpt}")
            continue

        for real in realisations:
            for cond in conditions:
                if (seed, real, cond) in completed_evals:
                    print(f"Evaluation (seed {seed}, real {real}, {cond}) already completed, skipping.")
                    continue
                
                print(f"Evaluating Clean Fridge (seed {seed}, real {real}, {cond})")
                eval_cmd = [
                    sys.executable, 'evaluate.py',
                    '--checkpoint', ckpt,
                    '--data-dir', 'data/disturbed',
                    '--on-threshold', '50',
                    '--condition', cond,
                    '--disturbance-realisation', str(real),
                    '--training-mode', 'clean'
                ]
                run_cmd(eval_cmd)

    print("All Clean Fridge factorial evaluations completed.")

if __name__ == "__main__":
    main()
