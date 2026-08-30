"""
data.py - UK-DALE Data Loading, Preprocessing, and Windowing for Seq2Point NILM

RESEARCH PROTOCOL COMPLIANT (Protocol §0, Stage 1)
- Block-averaging resample to 6s (.resample('6s').mean())
- Forward-fill up to 3 samples (18s) maximum, drop longer gaps
- Sliding windows: window_length=599, stride=1, X[i]=agg[i:i+599], y[i]=app[i+299]
- Split: train 70% / val 15% / test 15% (chronological)
- Z-score normalization using train-split statistics only -> params_<appliance>.json
- Precomputed .npy float32 arrays (Memory-safe memmap streaming generation)
- Cap training windows at 400,000 (fixed seed)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def load_channel(path: str | Path) -> pd.Series:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Channel file not found: {path}")

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "power"],
        dtype={"timestamp": np.float64, "power": np.float32},
    )

    df["datetime"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="s", utc=True)
    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    series = pd.Series(df["power"].values, index=df["datetime"], name=path.stem)
    return series

def find_channel_for_appliance(house_dir: Path, appliance: str) -> int | None:
    labels_file = house_dir / "labels.dat"
    if not labels_file.exists():
        return None

    appliance_clean = appliance.lower().replace("-", " ").replace("_", " ").strip()
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                ch_num_str, label = parts
                label_clean = label.lower().replace("-", " ").replace("_", " ").strip()
                if appliance_clean in label_clean or label_clean in appliance_clean:
                    try:
                        return int(ch_num_str)
                    except ValueError:
                        pass
    return None

def process_dataset(
    data_dir: str | Path,
    house: int,
    appliance: str,
    output_dir: str | Path,
    channel: int | None = None,
    max_train_windows: int = 400_000,
    seed: int = 42,
    chunk_size: int = 50_000,
):
    house_dir = Path(data_dir) / f"house_{house}"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    agg_file = house_dir / "channel_1.dat"
    if not agg_file.exists():
        print(f"Error: Aggregate file {agg_file} does not exist.")
        sys.exit(1)

    if channel is None:
        channel = find_channel_for_appliance(house_dir, appliance)

    if channel is None:
        print(f"SOURCE-VERIFICATION-REQUIRED: channel mapping for house {house} appliance '{appliance}'")
        sys.exit(1)

    app_file = house_dir / f"channel_{channel}.dat"
    if not app_file.exists():
        print(f"Error: Appliance file {app_file} does not exist.")
        sys.exit(1)

    print(f"Loading UK-DALE House {house} data...")
    print(f"  Aggregate file: {agg_file}")
    print(f"  Appliance file: {appliance} (Channel {channel})")

    s_agg_raw = load_channel(agg_file)
    s_app_raw = load_channel(app_file)

    print("Resampling series to 6s using block-averaging (.resample('6s').mean())...")
    s_agg_6s = s_agg_raw.resample("6s").mean()
    s_app_6s = s_app_raw.resample("6s").mean()

    start_time = max(s_agg_6s.index.min(), s_app_6s.index.min())
    end_time = min(s_agg_6s.index.max(), s_app_6s.index.max())

    common_grid = pd.date_range(start=start_time, end=end_time, freq="6s", tz="UTC")
    total_common_bins = len(common_grid)
    
    df_aligned = pd.DataFrame(
        {
            "aggregate": s_agg_6s.reindex(common_grid),
            "appliance": s_app_6s.reindex(common_grid),
        },
        index=common_grid,
    )

    both_valid_before = (df_aligned["aggregate"].notna() & df_aligned["appliance"].notna()).sum()
    coverage = both_valid_before / total_common_bins * 100 if total_common_bins > 0 else 0.0

    df_filled = df_aligned.ffill(limit=3)
    both_valid_after = (df_filled["aggregate"].notna() & df_filled["appliance"].notna()).sum()
    short_gap_filled = both_valid_after - both_valid_before
    remaining_missing = total_common_bins - both_valid_after

    df_clean = df_filled.dropna()
    
    time_diffs = df_clean.index.to_series().diff().dt.total_seconds()
    segment_ids = (time_diffs > 6.5).cumsum().values
    
    unique_segments, segment_counts = np.unique(segment_ids, return_counts=True)
    num_segments = len(unique_segments)
    
    window_length = 599
    midpoint_offset = 299
    
    # PASS 1: Determine exact windows without loading all in RAM
    valid_window_starts = []
    
    start_idx = 0
    for count in segment_counts:
        if count >= window_length:
            num_windows = count - window_length + 1
            valid_window_starts.extend(range(start_idx, start_idx + num_windows))
        start_idx += count
        
    total_valid_windows = len(valid_window_starts)
    naive_windows = max(0, len(df_clean) - window_length + 1)
    discarded_windows = naive_windows - total_valid_windows
    
    print("\n--- VALIDATION NUMBERS ---")
    print(f"Total common bins: {total_common_bins:,}")
    print(f"Original-observation coverage: {both_valid_before:,} ({coverage:.2f}%)")
    print(f"Short-gap filled: {short_gap_filled:,}")
    print(f"Remaining missing: {remaining_missing:,}")
    print(f"Contiguous valid segments: {num_segments:,}")
    print(f"Discarded windows: {discarded_windows:,}")

    n_train_full = int(total_valid_windows * 0.70)
    n_val = int(total_valid_windows * 0.15)
    n_test = total_valid_windows - n_train_full - n_val

    # Capping train
    train_starts_full = np.array(valid_window_starts[:n_train_full])
    if len(train_starts_full) > max_train_windows:
        rng = np.random.RandomState(seed)
        sub_indices = np.sort(rng.choice(len(train_starts_full), size=max_train_windows, replace=False))
        train_starts = train_starts_full[sub_indices]
    else:
        train_starts = train_starts_full
        
    val_starts = np.array(valid_window_starts[n_train_full : n_train_full + n_val])
    test_starts = np.array(valid_window_starts[n_train_full + n_val :])

    print("\n--- Split Sizes ---")
    print(f"Train windows: {len(train_starts):,}")
    print(f"Validation windows: {len(val_starts):,}")
    print(f"Test windows: {len(test_starts):,}")

    agg_vals = df_clean['aggregate'].values.astype(np.float32)
    app_vals = df_clean['appliance'].values.astype(np.float32)

    # Compute normalization from training set using chunks
    print("\nComputing normalization statistics...")
    train_sum_x = 0.0
    train_sum_sq_x = 0.0
    train_sum_y = 0.0
    train_sum_sq_y = 0.0
    
    n_samples = len(train_starts)
    
    for i in range(0, n_samples, chunk_size):
        chunk_starts = train_starts[i : i + chunk_size]
        
        # Build X chunk using strided view trick for memory efficiency
        shape_x = (len(chunk_starts), window_length)
        # Note: the starts are not contiguous in memory, so we must slice manually
        # To be completely safe and fast:
        X_chunk = np.empty((len(chunk_starts), window_length), dtype=np.float32)
        y_chunk = np.empty((len(chunk_starts),), dtype=np.float32)
        
        for idx, st in enumerate(chunk_starts):
            X_chunk[idx] = agg_vals[st : st + window_length]
            y_chunk[idx] = app_vals[st + midpoint_offset]
            
        train_sum_x += X_chunk.sum()
        train_sum_sq_x += (X_chunk ** 2).sum()
        train_sum_y += y_chunk.sum()
        train_sum_sq_y += (y_chunk ** 2).sum()
        
    x_mean = float(train_sum_x / (n_samples * window_length))
    x_variance = (train_sum_sq_x / (n_samples * window_length)) - (x_mean ** 2)
    x_std = float(np.sqrt(x_variance)) if x_variance > 0 else 1.0
    
    y_mean = float(train_sum_y / n_samples)
    y_variance = (train_sum_sq_y / n_samples) - (y_mean ** 2)
    y_std = float(np.sqrt(y_variance)) if y_variance > 0 else 1.0

    print(f"Mean (X): {x_mean:.4f}, Std (X): {x_std:.4f}")
    print(f"Mean (y): {y_mean:.4f}, Std (y): {y_std:.4f}")

    norm_params = {
        "appliance": appliance,
        "house": house,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }
    
    params_path = out_dir / f"params_{appliance}.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(norm_params, f, indent=2)

    # PASS 2: Memory-mapped streaming write
    def write_split(name, starts, x_mean, x_std, y_mean, y_std, raw_y=False):
        n = len(starts)
        x_path = out_dir / f"{appliance}_{name}_X.npy"
        y_path = out_dir / f"{appliance}_{name}_y.npy"
        
        print(f"\nWriting {name} split -> X: {x_path}, y: {y_path}")
        X_mmap = np.lib.format.open_memmap(x_path, mode='w+', dtype=np.float32, shape=(n, window_length))
        y_mmap = np.lib.format.open_memmap(y_path, mode='w+', dtype=np.float32, shape=(n,))
        
        if raw_y:
            y_raw_path = out_dir / f"{appliance}_{name}_y_raw.npy"
            y_agg_raw_path = out_dir / f"{appliance}_{name}_agg_raw.npy"
            y_raw_mmap = np.lib.format.open_memmap(y_raw_path, mode='w+', dtype=np.float32, shape=(n,))
            y_agg_raw_mmap = np.lib.format.open_memmap(y_agg_raw_path, mode='w+', dtype=np.float32, shape=(n,))
        
        for i in range(0, n, chunk_size):
            chunk_starts = starts[i : i + chunk_size]
            X_chunk = np.empty((len(chunk_starts), window_length), dtype=np.float32)
            y_chunk = np.empty((len(chunk_starts),), dtype=np.float32)
            y_agg_raw_chunk = np.empty((len(chunk_starts),), dtype=np.float32)
            
            for idx, st in enumerate(chunk_starts):
                X_chunk[idx] = agg_vals[st : st + window_length]
                y_chunk[idx] = app_vals[st + midpoint_offset]
                y_agg_raw_chunk[idx] = agg_vals[st + midpoint_offset]
                
            # Write norm X
            X_mmap[i : i + len(chunk_starts)] = (X_chunk - x_mean) / x_std
            
            if raw_y:
                y_raw_mmap[i : i + len(chunk_starts)] = y_chunk
                y_agg_raw_mmap[i : i + len(chunk_starts)] = y_agg_raw_chunk
                
            # Write norm y
            y_mmap[i : i + len(chunk_starts)] = (y_chunk - y_mean) / y_std
            
        # Flush
        X_mmap.flush()
        y_mmap.flush()
        if raw_y:
            y_raw_mmap.flush()
            y_agg_raw_mmap.flush()
            
        print(f"Memory peak: {get_memory_mb():.1f} MB")

    t_start = time.time()
    
    write_split("train", train_starts, x_mean, x_std, y_mean, y_std, raw_y=False)
    write_split("val", val_starts, x_mean, x_std, y_mean, y_std, raw_y=False)
    write_split("test", test_starts, x_mean, x_std, y_mean, y_std, raw_y=True)

    print(f"\nGeneration runtime: {time.time() - t_start:.2f}s")

    # Data Integrity Checks
    print("\n--- DATA INTEGRITY CHECKS ---")
    splits = [
        (f"{appliance}_train_X.npy", len(train_starts), window_length),
        (f"{appliance}_train_y.npy", len(train_starts), None),
        (f"{appliance}_val_X.npy", len(val_starts), window_length),
        (f"{appliance}_val_y.npy", len(val_starts), None),
        (f"{appliance}_test_X.npy", len(test_starts), window_length),
        (f"{appliance}_test_y.npy", len(test_starts), None),
        (f"{appliance}_test_y_raw.npy", len(test_starts), None),
        (f"{appliance}_test_agg_raw.npy", len(test_starts), None)
    ]
    
    for fname, exp_rows, exp_cols in splits:
        path = out_dir / fname
        try:
            arr = np.load(path, mmap_mode="r")
            
            if exp_cols:
                if arr.shape != (exp_rows, exp_cols):
                    print(f"FAIL: {fname} shape {arr.shape} != expected {(exp_rows, exp_cols)}")
                    sys.exit(1)
            else:
                if arr.shape != (exp_rows,):
                    print(f"FAIL: {fname} shape {arr.shape} != expected ({exp_rows},)")
                    sys.exit(1)
                    
            if arr.dtype != np.float32:
                print(f"FAIL: {fname} dtype {arr.dtype} != float32")
                sys.exit(1)
                
            # Sample check for NaNs
            idx = np.random.choice(exp_rows, min(1000, exp_rows), replace=False)
            if np.isnan(arr[idx]).any() or np.isinf(arr[idx]).any():
                print(f"FAIL: {fname} contains NaNs/Infs")
                sys.exit(1)
                
            print(f"PASS: {fname} shape={arr.shape}, dtype={arr.dtype}, valid values")
            
        except Exception as e:
            print(f"FAIL: Could not verify {fname} - {e}")
            sys.exit(1)

    print("\nData integrity validation: PASS")

def main():
    parser = argparse.ArgumentParser(description="Preprocess UK-DALE dataset for Seq2Point NILM")
    parser.add_argument("--appliance", type=str, required=True, help="Appliance name (e.g. fridge, kettle)")
    parser.add_argument("--house", type=int, default=1, help="UK-DALE house number (default: 1)")
    parser.add_argument("--channel", type=int, default=None, help="Channel number (if known, overrides labels.dat)")
    parser.add_argument("--data-dir", type=str, default="ukdale", help="Root directory containing UK-DALE data")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for .npy and .json files")
    parser.add_argument("--max-train-windows", type=int, default=400_000, help="Maximum training windows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling")
    parser.add_argument("--chunk-size", type=int, default=50_000, help="Chunk size for streaming memmap")
    args = parser.parse_args()

    process_dataset(
        data_dir=args.data_dir,
        house=args.house,
        appliance=args.appliance,
        output_dir=args.output_dir,
        channel=args.channel,
        max_train_windows=args.max_train_windows,
        seed=args.seed,
        chunk_size=args.chunk_size
    )

if __name__ == "__main__":
    main()
