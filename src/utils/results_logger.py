import csv
import os
import hashlib

REQUIRED_SCHEMA = [
    "appliance", "condition", "pv_level", "ev_level", "voltage_level", 
    "severity_index", "seed", "disturbance_realisation", "training_mode", 
    "preprocessing", "on_threshold", "on_state_prevalence", "f1", "mae", 
    "energy_accuracy", "anr", "training_runtime_seconds", "evaluation_runtime_seconds",
    "total_pipeline_runtime_seconds"
]

OPTIONAL_SCHEMA = [
    "dataset", "model", "window_length", "batch_size", "epochs",
    "best_val_loss", "gpu_name", "gpu_vram_mb", "commit_hash",
    "requested_evaluation_realisation", "physical_data_realisation", "data_is_canonical"
]

def generate_experiment_id(row):
    """Create a unique experiment_id from the identifying fields."""
    key_fields = [
        str(row.get(k, "")) for k in 
        ["appliance", "condition", "pv_level", "ev_level", "voltage_level", 
         "severity_index", "seed", "disturbance_realisation", "training_mode", "preprocessing"]
    ]
    key_string = "_".join(key_fields)
    return hashlib.sha256(key_string.encode('utf-8')).hexdigest()[:16]

def log_result(result_dict, file_path="results/results.csv"):
    """
    Append safely to results.csv
    Never silently overwrite.
    Validate column types and missing fields.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    # Validation
    for col in REQUIRED_SCHEMA:
        if col not in result_dict:
            raise ValueError(f"Missing required column in result: {col}")

    # Enforce no extra garbage
    valid_cols = set(REQUIRED_SCHEMA + OPTIONAL_SCHEMA + ["experiment_id"])
    for col in result_dict.keys():
        if col not in valid_cols:
            raise ValueError(f"Invalid column provided: {col}")

    result_dict["experiment_id"] = generate_experiment_id(result_dict)
    
    file_exists = os.path.exists(file_path)
    existing_ids = set()
    
    if file_exists:
        with open(file_path, "r", newline='', encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_ids.add(row.get("experiment_id"))

    if result_dict["experiment_id"] in existing_ids:
        raise ValueError(f"Duplicate experiment ID detected: {result_dict['experiment_id']}")

    all_fields = ["experiment_id"] + REQUIRED_SCHEMA + OPTIONAL_SCHEMA

    with open(file_path, "a", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_fields)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: result_dict.get(k, "") for k in all_fields})
