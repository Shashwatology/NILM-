import os
import tarfile
import pandas as pd

def verify_iawe(tar_path="C:\\nilm\\data\\iawe\\electricity.tar.gz"):
    print(f"--- iAWE DATASET VERIFICATION ---")
    if not os.path.exists(tar_path):
        print(f"[BLOCKED] tar.gz file not found at {tar_path}")
        return

    # 1. Verify tar integrity & Archive contents
    print("[1] Verifying tar integrity...")
    try:
        with tarfile.open(tar_path, 'r:gz') as t:
            print("  [PASS] Tar integrity OK.")
            
            # 2. Inspect archive contents
            contents = t.getnames()
            print(f"  Total files in archive: {len(contents)}")
            
            # 3. Inspect filenames and sizes
            print("\n[2] Files:")
            for member in t.getmembers():
                if member.isfile() and member.name.endswith(".csv"):
                    print(f"  - {member.name} ({member.size / 1024 / 1024:.2f} MB)")
            
            # 4. CSV structure, timestamps, available fields
            print("\n[3] CSV Structure & Fields:")
            # Find a representative file, e.g. 1.csv or a random one
            csv_files = [m for m in contents if m.endswith(".csv")]
            if csv_files:
                sample_file = csv_files[0]
                with t.extractfile(sample_file) as f:
                    df = pd.read_csv(f, nrows=1000)
                    print(f"  Fields in {sample_file}: {list(df.columns)}")
                    
                    if 'timestamp' in df.columns:
                        diffs = df['timestamp'].diff().dropna()
                        print(f"  - Mean interval: {diffs.mean():.3f} s")
                        print(f"  - Median interval: {diffs.median():.3f} s")
                        
            # 5. Hierarchy
            print("\n[4] Appliance/Circuit/Meter Hierarchy:")
            # Typically iAWE has a water heater, fridge, AC, etc. mapped to meters.
            # We would parse a labels or metadata file if available in the tar.
            meta_files = [m for m in contents if "meta" in m.lower() or "label" in m.lower()]
            if meta_files:
                print(f"  Found metadata files: {meta_files}")
            else:
                print("  No explicit label/metadata file found in tar. Expected 1-12.csv mapping.")

    except tarfile.ReadError:
        print("  [ERROR] File is not a valid tar.gz archive.")

if __name__ == "__main__":
    verify_iawe()
