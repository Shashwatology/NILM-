import os
import zipfile
import pandas as pd

def extract_ukdale_house1(zip_path="ukdale.zip", target_dir="data"):
    print("--- EXTRACTING UK-DALE HOUSE 1 ---")
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Extract labels.dat
        labels_path = "house_1/labels.dat"
        z.extract(labels_path, path=target_dir)
        print(f"Extracted {labels_path}")
        
        # Parse labels.dat
        labels_full_path = os.path.join(target_dir, labels_path)
        labels_df = pd.read_csv(labels_full_path, sep=" ", header=None, names=["channel", "appliance"])
        
        agg_ch = labels_df[labels_df['appliance'] == 'aggregate']['channel'].values[0]
        fridge_ch = labels_df[labels_df['appliance'] == 'fridge']['channel'].values[0]
        kettle_ch = labels_df[labels_df['appliance'] == 'kettle']['channel'].values[0]
        
        print(f"Verified mappings - Aggregate: {agg_ch}, Fridge: {fridge_ch}, Kettle: {kettle_ch}")
        
        files_to_extract = [
            f"house_1/channel_{agg_ch}.dat",
            f"house_1/channel_{fridge_ch}.dat",
            f"house_1/channel_{kettle_ch}.dat"
        ]
        
        for f in files_to_extract:
            full_dest = os.path.join(target_dir, f)
            if not os.path.exists(full_dest):
                print(f"Extracting {f}...")
                z.extract(f, path=target_dir)
            else:
                print(f"Skipping {f} (already exists).")
                
    print("Extraction complete.")

if __name__ == "__main__":
    extract_ukdale_house1()
