import pandas as pd
import numpy as np
import os

def analyze_channel(path, name):
    print(f"--- Analyzing {name} ({path}) ---")
    df = pd.read_csv(path, sep=" ", header=None, names=["ts", "power"])
    df['ts'] = pd.to_datetime(df['ts'], unit='s')
    
    total_obs = len(df)
    start_date = df['ts'].min()
    end_date = df['ts'].max()
    
    zeros = (df['power'] == 0).sum()
    nans = df['power'].isna().sum()
    negs = (df['power'] < 0).sum()
    
    p_min = df['power'].min()
    p_max = df['power'].max()
    p_mean = df['power'].mean()
    
    print(f"Total observations: {total_obs}")
    print(f"Start date: {start_date}")
    print(f"End date: {end_date}")
    print(f"Zeros: {zeros} ({zeros/total_obs*100:.2f}%)")
    print(f"NaNs: {nans}")
    print(f"Negatives: {negs}")
    print(f"Range: [{p_min}, {p_max}], Mean: {p_mean:.2f}")
    
    return {
        "name": name,
        "total": total_obs,
        "start": start_date,
        "end": end_date,
        "zeros": zeros,
        "nans": nans,
        "negs": negs,
        "min": p_min,
        "max": p_max,
        "mean": p_mean
    }

if __name__ == "__main__":
    base_dir = "C:\\nilm\\data\\house_1"
    analyze_channel(os.path.join(base_dir, "channel_1.dat"), "Aggregate (Ch 1)")
    analyze_channel(os.path.join(base_dir, "channel_12.dat"), "Fridge (Ch 12)")
    analyze_channel(os.path.join(base_dir, "channel_10.dat"), "Kettle (Ch 10)")
