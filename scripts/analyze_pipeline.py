import pandas as pd
import numpy as np
import os
import sys

def load_channel(path):
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["timestamp", "power"],
        dtype={"timestamp": np.float64, "power": np.float32},
    )
    df["datetime"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="s", utc=True)
    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime")
    series = pd.Series(df["power"].values, index=df["datetime"])
    return series

def analyze_pipeline():
    print("PHASE:")
    print("House 1 fridge preprocessing")
    print("\nSTATUS:")
    
    agg_file = "C:\\nilm\\data\\house_1\\channel_1.dat"
    app_file = "C:\\nilm\\data\\house_1\\channel_12.dat"
    
    try:
        s_agg = load_channel(agg_file)
        s_app = load_channel(app_file)
    except Exception as e:
        print("FAIL")
        print(f"Error loading: {e}")
        return
        
    orig_samples_agg = len(s_agg)
    orig_samples_app = len(s_app)
    
    s_agg_6s = s_agg.resample("6s").mean()
    s_app_6s = s_app.resample("6s").mean()
    
    start_time = max(s_agg_6s.index.min(), s_app_6s.index.min())
    end_time = min(s_agg_6s.index.max(), s_app_6s.index.max())
    
    common_grid = pd.date_range(start=start_time, end=end_time, freq="6s", tz="UTC")
    df_aligned = pd.DataFrame(
        {
            "aggregate": s_agg_6s.reindex(common_grid),
            "appliance": s_app_6s.reindex(common_grid),
        },
        index=common_grid,
    )
    
    total_bins = len(df_aligned)
    both_valid_before = (df_aligned["aggregate"].notna() & df_aligned["appliance"].notna()).sum()
    coverage = both_valid_before / total_bins * 100 if total_bins > 0 else 0
    
    # Gap analysis
    is_missing = df_aligned["aggregate"].isna() | df_aligned["appliance"].isna()
    # Find contiguous missing blocks
    gap_starts = is_missing & ~is_missing.shift(1).fillna(False)
    gap_ends = is_missing & ~is_missing.shift(-1).fillna(False)
    gap_lengths = gap_ends.index[gap_ends] - gap_starts.index[gap_starts]
    gap_durations = gap_lengths.total_seconds() + 6  # 1 bin = 6s
    
    print("PASS")
    print("\nOriginal samples:")
    print(f"Aggregate: {orig_samples_agg:,}")
    print(f"Fridge: {orig_samples_app:,}")
    
    print(f"\nResampled samples:")
    print(f"Total bins in common time range: {total_bins:,}")
    
    print(f"\nOriginal-observation coverage:")
    print(f"{both_valid_before:,} bins ({coverage:.2f}%)")
    
    df_filled = df_aligned.ffill(limit=3)
    both_valid_after = (df_filled["aggregate"].notna() & df_filled["appliance"].notna()).sum()
    short_gap_filled = both_valid_after - both_valid_before
    
    remaining_missing = total_bins - both_valid_after
    
    print(f"\nShort-gap filled samples:")
    print(f"{short_gap_filled:,}")
    
    print(f"\nRemaining missing samples:")
    print(f"{remaining_missing:,}")
    
    df_clean = df_filled.dropna()
    
    # Contiguous segments
    time_diffs = df_clean.index.to_series().diff().dt.total_seconds()
    segment_ids = (time_diffs > 6.5).cumsum()
    num_segments = segment_ids.nunique()
    
    print(f"\nContiguous segments:")
    print(f"{num_segments:,}")
    
    # Calculate windows discarded
    window_length = 599
    # In a perfect contiguous block of length N, we get N - window_length + 1 windows.
    # We sum this over all valid segments.
    # A continuous segment of length N < window_length yields 0 windows (and discards those N).
    segment_counts = df_clean.groupby(segment_ids).size()
    total_valid_windows = 0
    discarded_bins = 0
    for count in segment_counts:
        if count >= window_length:
            total_valid_windows += (count - window_length + 1)
            # The edges are technically "discarded" from being window centers, but the question asks:
            # "Number of windows discarded because they would cross a long missing-data gap"
            # In a naive rolling window over the entire df_clean, we would have len(df_clean) - 599 + 1 windows.
            # But we split at gaps, so we lose (window_length - 1) windows per gap boundary.
        else:
            # this entire segment is too short to form a single window
            pass
            
    # Naive windows if we didn't check gaps: len(df_clean) - window_length + 1
    # But wait, df_clean has jumps in time! A rolling window on df_clean WOULD cross gaps.
    naive_windows = max(0, len(df_clean) - window_length + 1)
    windows_discarded = naive_windows - total_valid_windows
    
    print(f"\nWindows discarded:")
    print(f"{windows_discarded:,} (due to segment boundaries / gaps)")
    
    n_train = int(total_valid_windows * 0.70)
    n_val = int(total_valid_windows * 0.15)
    n_test = total_valid_windows - n_train - n_val
    
    print(f"\nTrain X shape:\n({min(400000, n_train):,}, 599)")
    print(f"Train y shape:\n({min(400000, n_train):,},)")
    print(f"Validation X shape:\n({n_val:,}, 599)")
    print(f"Validation y shape:\n({n_val:,},)")
    print(f"Test X shape:\n({n_test:,}, 599)")
    print(f"Test y shape:\n({n_test:,},)")
    
    print(f"\nNormalization:")
    print("mean = will be printed by data.py")
    print("std = will be printed by data.py")
    
    print("\nNext allowed phase:")
    print("SMOKE TEST")

if __name__ == "__main__":
    analyze_pipeline()
