import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from data import load_channel, find_channel_for_appliance
from src.disturbances.pv import generate_pv_profile, _global_pv_reader
from src.disturbances.ev import generate_ev_profile, _global_ev_reader
from src.disturbances.voltage import generate_voltage_profile

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

# Parameters
pv_levels = [0.25, 0.50, 1.00]
ev_levels = [3300.0, 7400.0, 14800.0]
voltage_levels = [0.85, 0.70, 0.50]
appliances = {
    'kettle': (1.0, 0.0, 0.0),
    'fridge': (1.19, -0.26, 0.07)
}

def get_severity(rho, ev_level, v_ratio):
    s = 0
    if rho > 0: s = max(s, pv_levels.index(rho) + 1)
    if ev_level > 0: s = max(s, ev_levels.index(ev_level) + 1)
    if v_ratio < 1.0: s = max(s, voltage_levels.index(v_ratio) + 1)
    return s

def process_disturbed_dataset(
    appliance: str,
    house: int = 1,
    data_dir: str = r"C:\nilm\data",
    output_dir: str = r"data\disturbed",
    max_train_windows: int = 400_000,
    chunk_size: int = 50_000,
    n_realisations: int = 10
):
    house_dir = Path(data_dir) / f"house_{house}"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load base parameters for normalization (from local repo data/)
    params_path = Path("data") / f"params_{appliance}.json"
    with open(params_path, "r") as f:
        norm_params = json.load(f)
    x_mean = norm_params["x_mean"]
    x_std = norm_params["x_std"]
    y_mean = norm_params["y_mean"]
    y_std = norm_params["y_std"]
    
    alpha_z, alpha_i, alpha_p = appliances[appliance]
    
    channel = find_channel_for_appliance(house_dir, appliance)
    if channel is None:
        raise ValueError(f"Channel not found for {appliance}")
        
    print("Loading clean dataset base to extract identical splits...")
    s_agg_raw = load_channel(house_dir / "channel_1.dat")
    s_app_raw = load_channel(house_dir / f"channel_{channel}.dat")
    
    s_agg_6s = s_agg_raw.resample("6s").mean()
    s_app_6s = s_app_raw.resample("6s").mean()
    
    start_time = max(s_agg_6s.index.min(), s_app_6s.index.min())
    end_time = min(s_agg_6s.index.max(), s_app_6s.index.max())
    common_grid = pd.date_range(start=start_time, end=end_time, freq="6s", tz="UTC")
    
    df_aligned = pd.DataFrame({"aggregate": s_agg_6s.reindex(common_grid), "appliance": s_app_6s.reindex(common_grid)}, index=common_grid)
    df_filled = df_aligned.ffill(limit=3)
    df_clean = df_filled.dropna()
    
    time_diffs = df_clean.index.to_series().diff().dt.total_seconds()
    segment_ids = (time_diffs > 6.5).cumsum().values
    
    unique_segments, segment_counts = np.unique(segment_ids, return_counts=True)
    
    window_length = 599
    midpoint_offset = 299
    
    valid_window_starts = []
    start_idx = 0
    for count in segment_counts:
        if count >= window_length:
            num_windows = count - window_length + 1
            valid_window_starts.extend(range(start_idx, start_idx + num_windows))
        start_idx += count
        
    total_valid_windows = len(valid_window_starts)
    n_train_full = int(total_valid_windows * 0.70)
    n_val = int(total_valid_windows * 0.15)
    
    train_starts_full = np.array(valid_window_starts[:n_train_full])
    max_val_windows = int(max_train_windows * (0.15 / 0.70))
    max_test_windows = int(max_train_windows * (0.15 / 0.70))
    
    rng = np.random.RandomState(42) # Exactly as clean
    
    if len(train_starts_full) > max_train_windows:
        sub_indices = np.sort(rng.choice(len(train_starts_full), size=max_train_windows, replace=False))
        train_starts = train_starts_full[sub_indices]
    else:
        train_starts = train_starts_full
        
    val_starts_full = np.array(valid_window_starts[n_train_full : n_train_full + n_val])
    if len(val_starts_full) > max_val_windows:
        sub_indices_v = np.sort(rng.choice(len(val_starts_full), size=max_val_windows, replace=False))
        val_starts = val_starts_full[sub_indices_v]
    else:
        val_starts = val_starts_full
        
    test_starts_full = np.array(valid_window_starts[n_train_full + n_val :])
    if len(test_starts_full) > max_test_windows:
        sub_indices_t = np.sort(rng.choice(len(test_starts_full), size=max_test_windows, replace=False))
        test_starts = test_starts_full[sub_indices_t]
    else:
        test_starts = test_starts_full
    
    splits = [("train", train_starts), ("val", val_starts), ("test", test_starts)]
    agg_vals = df_clean['aggregate'].values.astype(np.float32)
    app_vals = df_clean['appliance'].values.astype(np.float32)
    target_timestamps = df_clean.index
    n_samples_total = len(df_clean)
    
    manifest = []
    
    for real_idx in range(n_realisations):
        seed = 42 + real_idx
        sev_idx = real_idx % 3
        
        rho = pv_levels[sev_idx]
        ev_l = ev_levels[sev_idx]
        v_r = voltage_levels[sev_idx]
        
        print(f"\n--- REALISATION {real_idx+1}/{n_realisations} (Seed: {seed}) ---")
        
        # Generate full PV and EV profiles aligned to df_clean time grid
        # We pass target_timestamps to generate_pv_profile
        p_pv_full = generate_pv_profile(n_samples_total, rho=rho, source_type="real_uk_power_networks_pv", target_timestamps=target_timestamps)
        p_ev_full = generate_ev_profile(n_samples_total, ev_level=ev_l, random_seed=seed, source_type="real_low_carbon_london_ev", target_timestamps=target_timestamps)
        
        conditions = [
            ('S0', 0.0, 0.0, 1.0),
            ('S1', rho, 0.0, 1.0),
            ('S2', 0.0, ev_l, 1.0),
            ('S3', 0.0, 0.0, v_r),
            ('S4', rho, ev_l, 1.0),
            ('S5', rho, 0.0, v_r),
            ('S6', 0.0, ev_l, v_r),
            ('S7', rho, ev_l, v_r)
        ]
        
        for cond, c_rho, c_ev, c_vr in conditions:
            sev = get_severity(c_rho, c_ev, c_vr)
            
            p_pv_active = p_pv_full if c_rho > 0 else np.zeros(n_samples_total, dtype=np.float32)
            p_ev_active = p_ev_full if c_ev > 0 else np.zeros(n_samples_total, dtype=np.float32)
            
            # S0 Deduplication: Only generate S0 arrays for real_0
            if cond == 'S0' and real_idx > 0:
                print(f"Skipping {cond} array generation for real_{real_idx} (deduplicated to real_0)")
            else:
            
                for split_name, starts in splits:
                    n = len(starts)
                    
                    # Check disk space
                    disk = psutil.disk_usage('C:')
                    if disk.free < 5 * 1024 * 1024 * 1024:
                        raise RuntimeError("Disk space critically low (< 5GB). Stopping.")
                    
                    x_path = out_dir / f"{appliance}_{split_name}_X_{cond}_real_{real_idx}.npy"
                    y_path = out_dir / f"{appliance}_{split_name}_y_{cond}_real_{real_idx}.npy"
                    
                    print(f"Generating {cond} {split_name} real_{real_idx}...")
                    
                    X_mmap = np.lib.format.open_memmap(x_path, mode='w+', dtype=np.float32, shape=(n, window_length))
                    y_mmap = np.lib.format.open_memmap(y_path, mode='w+', dtype=np.float32, shape=(n,))
                
                    for i in range(0, n, chunk_size):
                        chunk_starts = starts[i : i + chunk_size]
                        B = len(chunk_starts)
                        
                        idx_matrix = chunk_starts[:, None] + np.arange(window_length)
                        p_agg_clean_win = agg_vals[idx_matrix]
                        p_app_clean_win = app_vals[idx_matrix]
                        p_pv_win = p_pv_active[idx_matrix]
                        p_ev_win = p_ev_active[idx_matrix]
                        
                        v_prof_win = np.ones((B, window_length), dtype=np.float32) * 230.0
                        if c_vr < 1.0:
                            np.random.seed(seed + i)
                            duration = 10
                            dip_starts = np.random.randint(0, window_length - duration + 1, size=B)
                            for b in range(B):
                                v_prof_win[b, dip_starts[b]:dip_starts[b]+duration] = 230.0 * c_vr
                                
                        v_pu = v_prof_win / 230.0
                        p_app_d_win = p_app_clean_win * (alpha_z * (v_pu**2) + alpha_i * v_pu + alpha_p)
                        residual_clean_win = p_agg_clean_win - p_app_clean_win
                        p_agg_d_win = residual_clean_win + p_app_d_win + p_ev_win - p_pv_win
                        
                        delta_actual = p_agg_d_win - p_agg_clean_win
                        delta_expected = (p_app_d_win - p_app_clean_win) + p_ev_win - p_pv_win
                        if not np.allclose(delta_actual, delta_expected, rtol=1e-3, atol=1e-1):
                            raise ValueError(f"Accounting failed. Max diff: {np.max(np.abs(delta_actual - delta_expected))}")
                            
                        if np.isnan(p_agg_d_win).any() or np.isinf(p_agg_d_win).any():
                            raise ValueError("NaN/Inf in disturbed aggregate.")
                            
                        if np.any(p_pv_win < 0): raise ValueError("Negative PV")
                        if np.any(p_ev_win < 0): raise ValueError("Negative EV")
                        
                        X_mmap[i : i + B] = (p_agg_d_win - x_mean) / x_std
                        y_mmap[i : i + B] = (p_app_d_win[:, midpoint_offset] - y_mean) / y_std
                        
                    X_mmap.flush()
                    y_mmap.flush()
            
            # Record manifest (pointing to physical real_0 files for S0)
            p_idx = 0 if cond == 'S0' else real_idx
            manifest.append({
                'experiment_id': f"exp_{appliance}_{cond}_{real_idx}",
                'appliance': appliance,
                'condition': cond,
                'severity_index': sev,
                'disturbance_realisation': real_idx,
                'random_seed': seed,
                'pv_rho': c_rho,
                'ev_level': c_ev,
                'v_ratio': c_vr,
                'train_X': str(out_dir / f"{appliance}_train_X_{cond}_real_{p_idx}.npy"),
                'train_y': str(out_dir / f"{appliance}_train_y_{cond}_real_{p_idx}.npy"),
                'val_X': str(out_dir / f"{appliance}_val_X_{cond}_real_{p_idx}.npy"),
                'val_y': str(out_dir / f"{appliance}_val_y_{cond}_real_{p_idx}.npy"),
                'test_X': str(out_dir / f"{appliance}_test_X_{cond}_real_{p_idx}.npy"),
                'test_y': str(out_dir / f"{appliance}_test_y_{cond}_real_{p_idx}.npy")
            })
            
    # Save manifest
    pd.DataFrame(manifest).to_csv(out_dir / f"real_s0_s7_manifest_{appliance}.csv", index=False)
    
    # Save validation report
    with open(out_dir / f"real_s0_s7_generation_report_{appliance}.json", 'w') as f:
        json.dump({"status": "PASS", "message": "All integrity checks passed for full generation."}, f)
        
    print(f"Completed {appliance} generation successfully.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--appliance', required=True)
    args = parser.parse_args()
    process_disturbed_dataset(appliance=args.appliance)
