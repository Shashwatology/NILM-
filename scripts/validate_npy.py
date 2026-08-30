import numpy as np
import os
import argparse
import sys
from pathlib import Path

def validate_tensors(data_dir):
    data_dir = Path(data_dir)
    print("--- VALIDATING .npy TENSORS ---")
    splits = ["train", "val", "test"]
    expected_x_shape = 599
    
    for split in splits:
        x_path = data_dir / f"kettle_{split}_X.npy"
        y_path = data_dir / f"kettle_{split}_y.npy"
        
        if not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f"Missing {split} files!")
            sys.exit(1)
            
        try:
            x_mmap = np.load(x_path, mmap_mode="r")
            y_mmap = np.load(y_path, mmap_mode="r")
        except Exception as e:
            print(f"Error loading {split} files: {e}")
            sys.exit(1)
            
        print(f"[{split.upper()}] X shape: {x_mmap.shape}, y shape: {y_mmap.shape}")
        
        if len(x_mmap.shape) != 2 or x_mmap.shape[1] != expected_x_shape:
            print(f"FAIL: {split}_X has invalid shape.")
            sys.exit(1)
            
        if len(y_mmap.shape) != 1:
            print(f"FAIL: {split}_y has invalid shape.")
            sys.exit(1)
            
        if x_mmap.shape[0] != y_mmap.shape[0]:
            print(f"FAIL: {split} X and y sample counts do not match!")
            sys.exit(1)
            
        # We can't easily check for NaNs on massive mmaps without loading, but we can do a random sample
        sample_size = min(1000, x_mmap.shape[0])
        idx = np.random.choice(x_mmap.shape[0], sample_size, replace=False)
        x_sample = x_mmap[idx]
        y_sample = y_mmap[idx]
        
        if np.isnan(x_sample).any() or np.isnan(y_sample).any():
            print(f"FAIL: {split} contains NaNs (found in sample).")
            sys.exit(1)
            
        print(f"  {split} validation PASSED.")
        
    print("\nAll tensor validations passed.")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    validate_tensors(args.data_dir)
