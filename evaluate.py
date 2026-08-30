"""
evaluate.py - Stage 4 Evaluation Script
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from src.training.dataset import NILMDataset
from src.utils.results_logger import log_result
from model import Seq2Point

def calculate_anr(target, aggregate):
    """Calculate Appliance-to-Noise Ratio (ANR) in dB."""
    noise = aggregate - target
    var_target = np.var(target)
    var_noise = np.var(noise)
    
    if var_noise == 0:
        return 0.0 if var_target == 0 else float('inf')
    
    anr = 10 * np.log10(var_target / var_noise)
    return float(anr)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Seq2Point Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory with .npy files")
    parser.add_argument("--on-threshold", type=float, required=True, help="ON power threshold in watts")
    
    # Optional metadata arguments for results.csv
    parser.add_argument("--condition", type=str, default="S0")
    parser.add_argument("--pv-level", type=float, default=0.0)
    parser.add_argument("--ev-level", type=str, default="none")
    parser.add_argument("--voltage-level", type=str, default="none")
    parser.add_argument("--severity-index", type=str, default="none")
    parser.add_argument("--disturbance-realisation", type=int, default=1)
    parser.add_argument("--training-mode", type=str, default="clean")
    parser.add_argument("--preprocessing", type=str, default="none")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
        
    cuda_available = torch.cuda.is_available() and "cuda" in args.device
    device = torch.device(args.device if cuda_available else "cpu")
    
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    
    appliance = ckpt.get("appliance", "unknown")
    seed = ckpt.get("seed", 1)
    batch_size = ckpt.get("batch_size", 256)
    
    # Load normalization params
    params_path = Path(args.data_dir) / f"params_{appliance}.json"
    if not params_path.exists():
        print(f"Missing normalization params: {params_path}")
        sys.exit(1)
        
    with open(params_path, "r") as f:
        norm_params = json.load(f)
        
    y_mean = norm_params["y_mean"]
    y_std = norm_params["y_std"]
    
    # Load dataset
    data_dir = Path(args.data_dir)
    
    physical_data_realisation = args.disturbance_realisation
    data_is_canonical = False
    
    if args.condition == "S0":
        physical_data_realisation = 0
        data_is_canonical = True
    
    if args.training_mode == "augmented" or args.data_dir.endswith("disturbed") or args.preprocessing == "disturbed":
        test_x_path = data_dir / f"{appliance}_test_X_{args.condition}_real_{physical_data_realisation}.npy"
        test_y_path = data_dir / f"{appliance}_test_y_{args.condition}_real_{physical_data_realisation}.npy"
        test_y_raw_path = data_dir / f"{appliance}_test_y_raw_{args.condition}_real_{physical_data_realisation}.npy"
        test_agg_raw_path = data_dir / f"{appliance}_test_agg_raw_{args.condition}_real_{physical_data_realisation}.npy"
    else:
        test_x_path = data_dir / f"{appliance}_test_X.npy"
        test_y_path = data_dir / f"{appliance}_test_y.npy"
        test_y_raw_path = data_dir / f"{appliance}_test_y_raw.npy"
        test_agg_raw_path = data_dir / f"{appliance}_test_agg_raw.npy"
    
    for p in [test_x_path, test_y_path]:
        if not p.exists():
            print(f"TODO: missing disturbed dataset for {args.condition} realisation {physical_data_realisation}")
            sys.exit(1)
            
    dataset = NILMDataset(test_x_path, test_y_path)
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=cuda_available
    )
    
    # Setup model
    model = Seq2Point().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    print("Running inference...")
    start_time = time.time()
    
    predictions = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            with autocast('cuda', enabled=cuda_available):
                preds = model(X_batch)
            predictions.append(preds.cpu().numpy())
            
    runtime_seconds = time.time() - start_time
    
    predictions = np.concatenate(predictions, axis=0).flatten()
    
    # Denormalize
    pred_watts = predictions * y_std + y_mean
    pred_watts = np.maximum(pred_watts, 0.0) # ReLU power
    
    # Load raw truths or denormalize if raw is missing
    if test_y_raw_path.exists():
        true_watts = np.load(test_y_raw_path, mmap_mode="r")
    else:
        true_norm = np.load(test_y_path, mmap_mode="r").flatten()
        true_watts = true_norm * y_std + y_mean
        true_watts = np.maximum(true_watts, 0.0)
        
    if test_agg_raw_path.exists():
        agg_watts = np.load(test_agg_raw_path, mmap_mode="r")
    else:
        # Without raw aggregate, ANR is approximate or N/A
        agg_watts = np.zeros_like(true_watts)
        
    if len(pred_watts) != len(true_watts):
        print(f"Shape mismatch: preds {len(pred_watts)} vs true {len(true_watts)}")
        sys.exit(1)
        
    print("Calculating metrics...")
    
    # MAE
    mae = float(np.mean(np.abs(pred_watts - true_watts)))
    
    # Energy Accuracy
    sum_pred = np.sum(pred_watts, dtype=np.float64)
    sum_true = np.sum(true_watts, dtype=np.float64)
    energy_accuracy = 1.0 - (abs(sum_pred - sum_true) / (sum_true if sum_true > 0 else 1.0))
    energy_accuracy = float(energy_accuracy)
    
    # States
    pred_on = pred_watts > args.on_threshold
    true_on = true_watts > args.on_threshold
    
    on_state_prevalence = float(np.mean(true_on))
    
    tp = np.sum(pred_on & true_on)
    fp = np.sum(pred_on & ~true_on)
    fn = np.sum(~pred_on & true_on)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # ANR
    anr = calculate_anr(true_watts, agg_watts)
    
    print("\n--- RESULTS ---")
    print(f"F1 Score:        {f1:.4f}")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")
    print(f"MAE:             {mae:.2f} W")
    print(f"Energy Accuracy: {energy_accuracy:.4f}")
    print(f"ANR:             {anr:.2f} dB")
    print(f"ON Prevalence:   {on_state_prevalence:.4f}")
    
    training_runtime = 0.0
    log_file = Path(f"results/{appliance}_{args.training_mode}_seed{seed}_training_log.csv")
    if not log_file.exists():
        log_file = Path("checkpoints/training_log.csv")
    if log_file.exists():
        df = pd.read_csv(log_file)
        df_seed = df[(df['seed'] == seed) & (df['appliance'] == appliance)]
        if not df_seed.empty:
            training_runtime = df_seed['epoch_seconds'].sum()
            
    result_dict = {
        "appliance": appliance,
        "condition": args.condition,
        "pv_level": args.pv_level,
        "ev_level": args.ev_level,
        "voltage_level": args.voltage_level,
        "severity_index": args.severity_index,
        "seed": seed,
        "requested_evaluation_realisation": args.disturbance_realisation,
        "physical_data_realisation": physical_data_realisation,
        "data_is_canonical": data_is_canonical,
        "disturbance_realisation": args.disturbance_realisation,
        "training_mode": args.training_mode,
        "preprocessing": args.preprocessing,
        "on_threshold": args.on_threshold,
        "on_state_prevalence": on_state_prevalence,
        "f1": f1,
        "mae": mae,
        "energy_accuracy": energy_accuracy,
        "anr": anr,
        "training_runtime_seconds": training_runtime,
        "evaluation_runtime_seconds": runtime_seconds,
        "total_pipeline_runtime_seconds": training_runtime + runtime_seconds,
        "dataset": "UK-DALE",
        "model": "Seq2Point",
        "window_length": 599,
        "batch_size": ckpt.get("batch_size", ""),
        "epochs": ckpt.get("epoch", ""),
        "best_val_loss": ckpt.get("best_val_loss", ""),
        "gpu_name": ckpt.get("environment_metadata", {}).get("gpu", ""),
        "gpu_vram_mb": ckpt.get("environment_metadata", {}).get("vram_total", "")
    }
    
    try:
        log_result(result_dict, "results/results.csv")
        print("Logged to results/results.csv")
    except Exception as e:
        print(f"Failed to log results: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
