import os
import zipfile
import pandas as pd
import numpy as np

def verify_ukdale(zip_path="C:\\nilm\\data\\ukdale.zip"):
    print(f"--- UK-DALE DATASET VERIFICATION ---")
    if not os.path.exists(zip_path):
        print(f"[BLOCKED] ZIP file not found at {zip_path}")
        return

    # 1. Verify ZIP integrity & Archive contents
    print("[1] Verifying ZIP integrity...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            bad_file = z.testzip()
            if bad_file:
                print(f"  [ERROR] Corrupted file in ZIP: {bad_file}")
                return
            print("  [PASS] ZIP integrity OK.")
            
            # 2. Inspect archive contents
            contents = z.namelist()
            print(f"  Total files in archive: {len(contents)}")
            
            # 3. Locate house_1
            house_1_files = [f for f in contents if f.startswith("house_1/")]
            if not house_1_files:
                print("  [ERROR] house_1 directory not found in archive.")
                return
            print(f"  [PASS] house_1 found with {len(house_1_files)} files.")

            # 4. Inspect labels.dat
            labels_path = "house_1/labels.dat"
            if labels_path not in contents:
                print(f"  [ERROR] {labels_path} not found.")
            else:
                with z.open(labels_path) as f:
                    labels_df = pd.read_csv(f, sep=" ", header=None, names=["channel", "appliance"])
                    print("\n[2] Identifying Appliances:")
                    print(labels_df[labels_df['appliance'].isin(['aggregate', 'fridge', 'kettle'])].to_string(index=False))

            # 5. Inspect timestamps & missingness
            # We would extract these files first, but for now we just verify they exist
            print("\n[3] Timestamp & Missingness check:")
            for ch in ["channel_1.dat", "channel_10.dat", "channel_12.dat"]:
                ch_path = f"house_1/{ch}"
                if ch_path in contents:
                    print(f"  [FOUND] {ch_path}")
                    # If we wanted to parse and calculate empirical intervals without extracting all:
                    # we could read the first N rows and calculate diffs.
                    with z.open(ch_path) as f:
                        # read 100k lines to get an empirical sampling interval estimate
                        df = pd.read_csv(f, sep=" ", header=None, names=["ts", "power"], nrows=100000)
                        diffs = df['ts'].diff().dropna()
                        print(f"    - Mean interval: {diffs.mean():.3f} s")
                        print(f"    - Median interval: {diffs.median():.3f} s")
                        print(f"    - Min: {diffs.min():.1f} s, Max: {diffs.max():.1f} s")
                else:
                    print(f"  [MISSING] {ch_path}")

    except zipfile.BadZipFile:
        print("  [ERROR] File is not a valid ZIP archive.")

if __name__ == "__main__":
    verify_ukdale()
