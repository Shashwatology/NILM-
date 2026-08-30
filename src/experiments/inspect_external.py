import os
import zipfile
import hashlib
import json
import pandas as pd
import io

def sha256_checksum(filepath):
    h = hashlib.sha256()
    b = bytearray(128*1024)
    mv = memoryview(b)
    with open(filepath, 'rb', buffering=0) as f:
        while n := f.readinto(mv):
            h.update(mv[:n])
    return h.hexdigest()

def inspect_archive(filepath):
    if not os.path.exists(filepath):
        return None
    
    size_mb = os.path.getsize(filepath) / (1024*1024)
    checksum = sha256_checksum(filepath)
    
    try:
        with zipfile.ZipFile(filepath, 'r') as z:
            files = z.namelist()
            return {
                'format': 'ZIP',
                'size_mb': round(size_mb, 2),
                'sha256': checksum,
                'files_contained': len(files),
                'file_list': files[:10]
            }
    except zipfile.BadZipFile:
        return None

def inspect_pv(filepath):
    with zipfile.ZipFile(filepath, 'r') as z:
        # Find the inner zip
        inner_zips = [f for f in z.namelist() if f.endswith('.zip') and 'csv files only' in f]
        if not inner_zips:
            return {"error": "No inner PV zip found"}
            
        with z.open(inner_zips[0]) as f_inner:
            with zipfile.ZipFile(f_inner) as z_inner:
                csv_files = [f for f in z_inner.namelist() if f.endswith('.csv')]
                
                # Let's inspect the first 2 CSVs to understand site separation
                if not csv_files:
                    return {"error": "No CSV files found in inner PV zip"}
                
                target_csv = csv_files[0]
                with z_inner.open(target_csv) as f_csv:
                    df = pd.read_csv(f_csv, nrows=100)
                    
                    # Also find total number of unique sites if file structure is by site
                    # The filenames look like Site_1.csv, Site_2.csv?
                    return {
                        'target_file_inspected': target_csv,
                        'total_csv_files': len(csv_files),
                        'csv_file_examples': csv_files[:5],
                        'columns': list(df.columns),
                        'head': df.head(5).to_dict(orient='records')
                    }

def inspect_ev(filepath):
    with zipfile.ZipFile(filepath, 'r') as z:
        # Find the inner zip for residential trials
        inner_zips = [f for f in z.namelist() if 'Residential trials.zip' in f]
        if not inner_zips:
            return {"error": "No inner residential EV zip found"}
            
        with z.open(inner_zips[0]) as f_inner:
            with zipfile.ZipFile(f_inner) as z_inner:
                csv_files = [f for f in z_inner.namelist() if f.endswith('.csv')]
                
                if not csv_files:
                    return {"error": "No CSV files found in inner EV zip"}
                
                target_csv = csv_files[0]
                with z_inner.open(target_csv) as f_csv:
                    df = pd.read_csv(f_csv, nrows=100)
                    
                    return {
                        'target_file_inspected': target_csv,
                        'total_csv_files': len(csv_files),
                        'csv_file_examples': csv_files[:5],
                        'columns': list(df.columns),
                        'head': df.head(5).to_dict(orient='records')
                    }

def run_inspection():
    pv_path = r'C:\nilm\data\external\PV_Data.zip'
    ev_path = r'C:\nilm\data\external\EV_Load_Profiles.zip'
    
    report = {
        'PV_Archive': inspect_archive(pv_path),
        'EV_Archive': inspect_archive(ev_path),
    }
    
    if report['PV_Archive']:
        report['PV_Contents'] = inspect_pv(pv_path)
    
    if report['EV_Archive']:
        report['EV_Contents'] = inspect_ev(ev_path)
        
    with open('results/external_inspection_raw.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
        
    print("Nested inspection complete.")

if __name__ == '__main__':
    run_inspection()
