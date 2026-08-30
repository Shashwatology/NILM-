import pandas as pd
import os
import shutil

if os.path.exists('results/results.csv'):
    df = pd.read_csv('results/results.csv')
    df_clean = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'clean')]
    
    expected_rows = 240
    actual_rows = len(df_clean)
    
    if 'requested_evaluation_realisation' in df.columns:
        col = 'requested_evaluation_realisation'
    else:
        col = 'disturbance_realisation'
        
    unique_rows = df_clean[['seed', col, 'condition']].drop_duplicates().shape[0]
    duplicate_rows = actual_rows - unique_rows
    missing_rows = expected_rows - unique_rows
    
    metrics = ['f1', 'mae', 'energy_accuracy', 'anr']
    invalid_rows = 0
    for metric in metrics:
        invalid_rows += df_clean[metric].isna().sum()
        
    coverage = "PASS" if missing_rows == 0 else "FAIL"
    integrity = "PASS" if (duplicate_rows == 0 and invalid_rows == 0) else "FAIL"
    status = "PASS" if (coverage == "PASS" and integrity == "PASS") else "BLOCKED"
    sci_comp = "COMPLETE" if status == "PASS" else "INCOMPLETE"
    
    total, used, free = shutil.disk_usage("/")
    free_gb = free / (2**30)
    
    print("PHASE:")
    print("FINAL FRIDGE FACTORIAL EVALUATION\n")
    print("STATUS:")
    print(f"{status}\n")
    print("Clean evaluation rows:")
    print(f"{actual_rows}\n")
    print("Expected:")
    print(f"{expected_rows}\n")
    print("Missing:")
    print(f"{missing_rows}\n")
    print("Duplicates:")
    print(f"{duplicate_rows}\n")
    print("Invalid:")
    print(f"{int(invalid_rows)}\n")
    print("Coverage:")
    print(f"{coverage}\n")
    print("results.csv integrity:")
    print(f"{integrity}\n")
    print("Disk free:")
    print(f"{free_gb:.2f} GB\n")
    print("Scientific experimental computation:")
    print(f"{sci_comp}\n")
    print("Next allowed phase:")
    print("ANALYSIS AND PAPER WRITING\n")

else:
    print("results.csv not found!")
