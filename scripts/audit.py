import pandas as pd
import numpy as np
import torch
import json
from pathlib import Path
from model import Seq2Point
from src.training.dataset import NILMDataset
from torch.utils.data import DataLoader
import time
from torch.amp import autocast

def get_training_runtime(seed):
    log_file = f"results/fridge_clean_seed{seed}_training_log.csv"
    if not Path(log_file).exists():
        if seed == 3: # Maybe it's still in checkpoints/training_log.csv if not copied
            log_file = "checkpoints/training_log.csv"
        else:
            return 0.0
            
    df = pd.read_csv(log_file)
    df_seed = df[df['seed'] == seed]
    if len(df_seed) == 0:
        return 0.0
    return df_seed['epoch_seconds'].sum()

def get_total_runtime(seed):
    return get_training_runtime(seed)

def evaluate_seed(seed):
    ckpt_path = f"checkpoints/fridge_seed{seed}_clean_best.pt"
    if not Path(ckpt_path).exists():
        print(f"Checkpoint not found for seed {seed}")
        return None
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    appliance = ckpt.get("appliance", "fridge")
    
    norm_path = f"data/params_{appliance}.json"
    with open(norm_path, 'r') as f:
        params = json.load(f)
        y_mean = params['y_mean']
        y_std = params['y_std']
        
    test_x_path = "data/test_X.npy"
    test_y_path = "data/test_y.npy"
    test_y_raw_path = "data/test_y_raw.npy"
    
    dataset = NILMDataset(test_x_path, test_y_path)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    
    model = Seq2Point().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    predictions = []
    start_eval = time.time()
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            with autocast('cuda', enabled=True):
                preds = model(X_batch)
            predictions.append(preds.cpu().numpy())
    eval_time = time.time() - start_eval
            
    predictions = np.concatenate(predictions, axis=0).flatten()
    pred_watts = predictions * y_std + y_mean
    pred_watts = np.maximum(pred_watts, 0.0)
    
    true_watts = np.load(test_y_raw_path, mmap_mode="r")
    
    sum_pred = np.sum(pred_watts, dtype=np.float64)
    sum_true = np.sum(true_watts, dtype=np.float64)
    
    energy_accuracy = 1.0 - (abs(sum_pred - sum_true) / (sum_true if sum_true > 0 else 1.0))
    
    training_time = get_training_runtime(seed)
    
    return {
        "energy_accuracy": float(energy_accuracy),
        "training_time": training_time,
        "eval_time": eval_time,
        "total_time": training_time + eval_time
    }

if __name__ == "__main__":
    for seed in [1, 2, 3]:
        print(f"Seed {seed}:")
        res = evaluate_seed(seed)
        if res:
            print(f"  Energy Accuracy: {res['energy_accuracy']:.4f}")
            print(f"  Training Runtime: {res['training_time']:.2f}s")
            print(f"  Evaluation Runtime: {res['eval_time']:.2f}s")
            print(f"  Total Pipeline Runtime: {res['total_time']:.2f}s")
