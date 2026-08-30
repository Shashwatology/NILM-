import csv
import os

file_path = 'results/results.csv'
temp_path = 'results/results_fixed.csv'

all_fields = [
    "experiment_id", "appliance", "condition", "pv_level", "ev_level", "voltage_level", 
    "severity_index", "seed", "disturbance_realisation", "training_mode", 
    "preprocessing", "on_threshold", "on_state_prevalence", "f1", "mae", 
    "energy_accuracy", "anr", "training_runtime_seconds", "evaluation_runtime_seconds",
    "total_pipeline_runtime_seconds",
    "dataset", "model", "window_length", "batch_size", "epochs",
    "best_val_loss", "gpu_name", "gpu_vram_mb", "commit_hash",
    "requested_evaluation_realisation", "physical_data_realisation", "data_is_canonical"
]

with open(file_path, 'r', encoding='utf-8') as f_in, open(temp_path, 'w', newline='', encoding='utf-8') as f_out:
    reader = csv.reader(f_in)
    writer = csv.writer(f_out)
    
    header = next(reader)
    # the original header had 29 columns
    writer.writerow(all_fields)
    
    for row in reader:
        if len(row) == 29:
            # Old row: add missing 3 columns
            # requested_evaluation_realisation = row[8] (disturbance_realisation is index 8 if experiment_id is 0)
            dist_real = row[8]
            row.extend([dist_real, dist_real, "False"])
            writer.writerow(row)
        elif len(row) == 32:
            writer.writerow(row)
        else:
            print(f"Skipping weird row with {len(row)} columns")

os.replace(temp_path, file_path)
print("CSV fixed.")
