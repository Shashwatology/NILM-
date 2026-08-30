import pandas as pd
import json
import os

if os.path.exists('results/results.csv'):
    df = pd.read_csv('results/results.csv')
    df_clean = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'clean')]
    
    expected_rows = 240
    actual_rows = len(df_clean)
    
    # Check duplicates
    if 'requested_evaluation_realisation' in df_clean.columns:
        col = 'requested_evaluation_realisation'
    else:
        col = 'disturbance_realisation'
        
    unique_rows = df_clean[['seed', col, 'condition']].drop_duplicates().shape[0]
    duplicate_rows = actual_rows - unique_rows
    
    missing_rows = expected_rows - unique_rows
    
    # Check invalid rows (e.g. missing metrics)
    metrics = ['f1', 'mae', 'energy_accuracy', 'anr']
    invalid_rows = 0
    for metric in metrics:
        invalid_rows += df_clean[metric].isna().sum()
        
    audit_data = {
        'expected_rows': expected_rows,
        'actual_rows': actual_rows,
        'missing_rows': missing_rows,
        'duplicate_rows': duplicate_rows,
        'invalid_rows': int(invalid_rows)
    }
    
    with open('results/fridge_clean_factorial_audit.json', 'w') as f:
        json.dump(audit_data, f, indent=4)
        
    print(json.dumps(audit_data, indent=4))
else:
    print("results.csv not found!")
