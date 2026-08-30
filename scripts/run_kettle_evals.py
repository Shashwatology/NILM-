import os
import sys
import subprocess

def run_cmd(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    seeds = [1, 2, 3]
    realisations = list(range(10))
    conditions = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
    
    for seed in seeds:
        ckpt = f"checkpoints/kettle_seed{seed}_clean_best.pt"
        if not os.path.exists(ckpt):
            print(f"Checkpoint not found: {ckpt}, skipping seed {seed}")
            continue
            
        for real in realisations:
            for cond in conditions:
                print(f"Evaluating Kettle Clean (seed {seed}, real {real}, {cond})")
                eval_cmd = [
                    sys.executable, 'evaluate.py',
                    '--checkpoint', ckpt,
                    '--data-dir', 'data/disturbed',
                    '--on-threshold', '2000',
                    '--condition', cond,
                    '--disturbance-realisation', str(real),
                    '--training-mode', 'clean'
                ]
                run_cmd(eval_cmd)

    print("All Kettle clean evaluations completed.")

if __name__ == "__main__":
    main()
