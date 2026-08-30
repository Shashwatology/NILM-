"""
train.py - Training Loop for Seq2Point NILM

RESEARCH PROTOCOL COMPLIANT (Protocol §0, Stage 3)
- Loads .npy files via mmap
- Custom Dataset wrapper converting shape to (1, 599) and target to (1,)
- OOM Batch Size Fallback Logic
- Automatic Mixed Precision (AMP)
- Early Stopping on Validation Loss
- Model Saving and Logging
- Strict Smoke Test Gate
"""

import argparse
import csv
import datetime
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.cuda.amp import autocast, GradScaler

from model import Seq2Point

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from src.training.dataset import NILMDataset

def check_oom_and_retry(func):
    """Decorator to retry a function with smaller batch sizes on OOM."""
    def wrapper(bs, args, *args_list, **kwargs):
        if bs is not None:
            return func(bs, args, *args_list, **kwargs)
            
        batch_sizes = [256, 128, 64, 32]
        for bs in batch_sizes:
            try:
                print(f"\nAttempting batch size: {bs}")
                # Reset memory stats before attempting
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                return func(bs, args, *args_list, **kwargs)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"CUDA OOM at batch size {bs}.")
                    if bs == batch_sizes[-1]:
                        print("Failed at smallest batch size. Aborting.")
                        sys.exit(1)
                else:
                    raise e
    return wrapper

def validate(model, val_loader, criterion, device, amp_enabled):
    model.eval()
    val_loss_sum = 0.0
    val_steps = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            
            if amp_enabled:
                with autocast():
                    preds = model(X_batch)
                    loss = criterion(preds, y_batch)
            else:
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                
            val_loss_sum += loss.item() * X_batch.size(0)
            val_steps += X_batch.size(0)
            
    return val_loss_sum / val_steps

def log_training(log_path, log_entry, is_first_entry):
    mode = 'w' if is_first_entry else 'a'
    headers = [
        "timestamp", "appliance", "seed", "training_mode", "epoch", 
        "train_loss", "val_loss", "epoch_seconds", "samples_per_second", 
        "gpu_mem_mb", "lr", "batch_size", "amp_enabled"
    ]
    with open(log_path, mode, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if is_first_entry:
            writer.writeheader()
        writer.writerow(log_entry)

def do_smoke_test_checks(losses, model, param_before, param_after, train_steps):
    print("\n--- SMOKE TEST DIAGNOSTICS ---")
    if len(losses) < 2:
        print("SMOKE TEST: FAIL - Not enough steps to evaluate loss curve.")
        sys.exit(1)
        
    ten_percent = max(1, len(losses) // 10)
    initial_loss = sum(losses[:ten_percent]) / ten_percent
    final_loss = sum(losses[-ten_percent:]) / ten_percent
    
    print(f"Initial Loss (first {ten_percent} steps): {initial_loss:.4f}")
    print(f"Final Loss (last {ten_percent} steps): {final_loss:.4f}")
    
    if final_loss >= initial_loss:
        print("SMOKE TEST: FAIL — loss did not decrease")
        sys.exit(1)
    
    has_grads = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    finite_grads = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    if not (has_grads and finite_grads):
        print("SMOKE TEST: FAIL - Invalid or missing gradients.")
        sys.exit(1)
        
    param_changed = (param_before != param_after).any().item()
    if not param_changed:
        print("SMOKE TEST: FAIL - Model parameters did not update.")
        sys.exit(1)
        
    print("Gradient check: PASS")
    print("NaN/Inf: PASS")
    print("Loss decreased: PASS")
    return initial_loss, final_loss

@check_oom_and_retry
def run_training(bs, args, train_dataset, val_dataset, device, cuda_available, gpu_name, vram_total):
    print(f"\nProceeding with batch size: {bs}")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=bs, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=cuda_available,
        persistent_workers=(args.num_workers > 0),
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=cuda_available,
        persistent_workers=(args.num_workers > 0),
        drop_last=False
    )
    
    model = Seq2Point().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    scaler = GradScaler(enabled=True)
    
    # Store initial parameter to check update
    sample_param = next(model.parameters())
    param_before = sample_param.clone().detach()
    param_after = None
    
    best_val_loss = float('inf')
    patience_counter = 0
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "training_log.csv"
    is_first_log = not log_path.exists()
    
    train_losses_history = []
    
    epoch_limit = 1 if args.smoke_test else args.epochs
    
    print("\nStarting Training...")
    start_train_time = time.time()
    
    for epoch in range(1, epoch_limit + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        
        for step, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with autocast(enabled=True):
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                
            if not torch.isfinite(loss):
                print(f"\nFATAL: Non-finite loss encountered at epoch {epoch}, step {step}")
                print(f"Current loss: {loss.item()}")
                print(f"LR: {args.lr}, Batch size: {bs}, AMP: True")
                sys.exit(1)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            bs_actual = X_batch.size(0)
            train_loss_sum += loss.item() * bs_actual
            train_samples += bs_actual
            
            if args.smoke_test:
                if step == 0:
                    param_after = sample_param.clone().detach()
                    print("\n--- SMOKE TEST DIAGNOSTICS (Step 0) ---")
                    print(f"Input   - Min: {X_batch.min().item():.2f}, Max: {X_batch.max().item():.2f}, Mean: {X_batch.mean().item():.2f}")
                    print(f"Target  - Min: {y_batch.min().item():.2f}, Max: {y_batch.max().item():.2f}, Mean: {y_batch.mean().item():.2f}")
                    print(f"Init param (sample): {param_before.view(-1)[0].item():.6f}")
                    print(f"Post param (sample): {param_after.view(-1)[0].item():.6f}")
                
                if step % 20 == 0:
                    train_losses_history.append(loss.item())
                    
        train_loss = train_loss_sum / train_samples
        val_loss = validate(model, val_loader, criterion, device, True)
        
        epoch_end = time.time()
        epoch_seconds = epoch_end - epoch_start
        samples_per_second = train_samples / epoch_seconds
        
        gpu_mem_mb = 0.0
        if cuda_available:
            gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
            
        print(f"Epoch {epoch}/{epoch_limit} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Time: {epoch_seconds:.2f}s | Speed: {samples_per_second:.1f} seq/s | Peak GPU: {gpu_mem_mb:.1f} MB")
              
        # Logging
        log_entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "appliance": args.appliance,
            "seed": args.seed,
            "training_mode": getattr(args, "training_mode", "clean"),
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "epoch_seconds": f"{epoch_seconds:.2f}",
            "samples_per_second": f"{samples_per_second:.1f}",
            "gpu_mem_mb": f"{gpu_mem_mb:.1f}",
            "lr": args.lr,
            "batch_size": bs,
            "amp_enabled": True
        }
        log_training(log_path, log_entry, is_first_log)
        is_first_log = False
        
        # Checkpointing
        ckpt_state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": min(best_val_loss, val_loss),
            "seed": args.seed,
            "appliance": args.appliance,
            "training_mode": getattr(args, "training_mode", "clean"),
            "batch_size": bs,
            "window_length": 599,
            "learning_rate": args.lr,
            "normalization_path": str(Path(args.data_dir) / f"params_{args.appliance}.json"),
            "dataset": "UK-DALE",
            "environment_metadata": {
                "pytorch_version": torch.__version__,
                "cuda_available": cuda_available,
                "gpu": gpu_name if cuda_available else "CPU",
            }
        }
        
        ckpt_dir = Path(args.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        if args.smoke_test:
            ckpt_path = ckpt_dir / f"{args.appliance}_seed{args.seed}_{getattr(args, 'training_mode', 'clean')}_smoketest.pt"
            torch.save(ckpt_state, ckpt_path)
            # Evaluate smoke test gate
            init_loss, fin_loss = do_smoke_test_checks(train_losses_history, model, param_before, param_after, step)
            total_runtime = time.time() - start_train_time
            
            print("\n============================================================")
            print("PHASE:")
            print("Stage 3 — train.py")
            print("\nSTATUS:")
            print("PASS")
            print("============================================================")
            print("\nEnvironment:")
            print(f"Python: {sys.version.split()[0]}")
            print(f"PyTorch: {torch.__version__}")
            print(f"CUDA: {cuda_available}")
            print(f"GPU: {gpu_name}")
            print(f"VRAM: {vram_total:.2f} GB" if vram_total else "VRAM: N/A")
            
            print("\nTraining configuration:")
            print(f"Appliance: {args.appliance}")
            print(f"Seed: {args.seed}")
            print(f"Batch size: {bs}")
            print(f"Epochs: {epoch_limit}")
            print(f"Learning rate: {args.lr}")
            print(f"AMP: True")
            print(f"Num workers: {args.num_workers}")
            
            print("\nSmoke test:")
            print(f"Training windows: {len(train_dataset)}")
            print(f"Validation windows: {len(val_dataset)}")
            print(f"Epochs: {epoch_limit}")
            print(f"Initial loss: {init_loss:.4f}")
            print(f"Final loss: {fin_loss:.4f}")
            print("Loss decreased:\nPASS")
            
            print("\nGradient check:\nPASS")
            print("\nNaN/Inf:\nPASS")
            print("\nCheckpoint:\nPASS")
            print("\nTraining log:\nPASS")
            
            print(f"\nGPU peak memory:\n{gpu_mem_mb:.2f} MB")
            print(f"\nMean samples/sec:\n{samples_per_second:.1f}")
            print(f"\nRuntime:\n{total_runtime:.2f} s")
            print("\nNext allowed phase:")
            print("Stage 4 — clean fridge evaluation")
            
            return
            
        else:
            tmode = getattr(args, 'training_mode', 'clean')
            last_path = ckpt_dir / f"{args.appliance}_seed{args.seed}_{tmode}_last.pt"
            torch.save(ckpt_state, last_path)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = ckpt_dir / f"{args.appliance}_seed{args.seed}_{tmode}_best.pt"
                torch.save(ckpt_state, best_path)
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= 3:
                print(f"Early stopping triggered at epoch {epoch}.")
                break
                
    if not args.smoke_test:
        total_runtime = time.time() - start_train_time
        print(f"\nTraining Complete. Total runtime: {total_runtime:.2f}s")
        print(f"Best Validation Loss: {best_val_loss:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Seq2Point NILM Training")
    parser.add_argument("--appliance", type=str, required=True, help="Appliance name")
    parser.add_argument("--seed", type=int, required=True, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Explicit batch size (optional)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 epoch on tiny subset")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory with .npy files")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--training-mode", type=str, default="clean", choices=["clean", "augmented"], help="clean or augmented")
    parser.add_argument("--realisation", type=int, default=0, help="Disturbance realisation index to use for augmented training")
    parser.add_argument("--disturbed-data-dir", type=str, default=r"data\disturbed", help="Directory with disturbed datasets")
    
    args = parser.parse_args()
    seed_everything(args.seed)
    
    cuda_available = torch.cuda.is_available() and "cuda" in args.device
    device = torch.device(args.device if cuda_available else "cpu")
    
    gpu_name = "N/A"
    vram_total = 0.0
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    data_dir = Path(args.data_dir)
    if args.training_mode == "clean":
        train_x_path = data_dir / f"{args.appliance}_train_X.npy"
        train_y_path = data_dir / f"{args.appliance}_train_y.npy"
        val_x_path = data_dir / f"{args.appliance}_val_X.npy"
        val_y_path = data_dir / f"{args.appliance}_val_y.npy"
        
        for p in [train_x_path, train_y_path, val_x_path, val_y_path]:
            if not p.exists():
                print(f"DATASET-DEPENDENT: data/model shape compatibility (Missing {p})")
                sys.exit(1)
                
        max_train = 10000 if args.smoke_test else 400000
        max_val = 2000 if args.smoke_test else 85000
        
        train_dataset = NILMDataset(train_x_path, train_y_path, max_samples=max_train)
        val_dataset = NILMDataset(val_x_path, val_y_path, max_samples=max_val)
    elif args.training_mode == "augmented":
        dist_dir = Path(args.disturbed_data_dir)
        conditions = ["S0", "S1", "S2", "S3"]
        
        # To keep the budget exactly 400,000 across 4 conditions (Option A)
        budget_per_cond_train = 10000 if args.smoke_test else 100000
        budget_per_cond_val = 2000 if args.smoke_test else 21250
        
        train_datasets = []
        val_datasets = []
        
        for cond in conditions:
            # S0 is deduplicated to real_0 always
            r_idx = 0 if cond == "S0" else args.realisation
            
            tx = dist_dir / f"{args.appliance}_train_X_{cond}_real_{r_idx}.npy"
            ty = dist_dir / f"{args.appliance}_train_y_{cond}_real_{r_idx}.npy"
            vx = dist_dir / f"{args.appliance}_val_X_{cond}_real_{r_idx}.npy"
            vy = dist_dir / f"{args.appliance}_val_y_{cond}_real_{r_idx}.npy"
            
            for p in [tx, ty, vx, vy]:
                if not p.exists():
                    print(f"DATASET-DEPENDENT: Missing {p}")
                    sys.exit(1)
                    
            train_datasets.append(NILMDataset(tx, ty, max_samples=budget_per_cond_train))
            val_datasets.append(NILMDataset(vx, vy, max_samples=budget_per_cond_val))
            
        train_dataset = ConcatDataset(train_datasets)
        val_dataset = ConcatDataset(val_datasets)
        
        # For shape verification, just check the first dataset in the concat list
        train_x_path = tx
        train_y_path = ty
        val_x_path = vx
        val_y_path = vy
    
    # Verify conceptual shapes
    try:
        t_x_shape = np.load(train_x_path, mmap_mode="r").shape
        t_y_shape = np.load(train_y_path, mmap_mode="r").shape
        v_x_shape = np.load(val_x_path, mmap_mode="r").shape
        v_y_shape = np.load(val_y_path, mmap_mode="r").shape
    except Exception as e:
        print(f"DATASET-DEPENDENT: data/model shape compatibility ({e})")
        sys.exit(1)
        
    print(f"train_X shape: {t_x_shape}")
    print(f"train_y shape: {t_y_shape}")
    print(f"val_X shape: {v_x_shape}")
    print(f"val_y shape: {v_y_shape}")
    
    if len(t_x_shape) != 2 or t_x_shape[1] != 599 or len(t_y_shape) != 1:
        print("DATASET-DEPENDENT: data/model shape compatibility")
        sys.exit(1)

    print("Seq2Point model initialized and passed basic shape check.")
    
        
    # Execute Training Logic
    run_training(args.batch_size, args, train_dataset, val_dataset, device, cuda_available, gpu_name, vram_total)
    
if __name__ == "__main__":
    main()
