import os
import csv
import pytest
from src.utils.results_logger import log_result

def test_results_logger(tmp_path):
    results_file = tmp_path / "results.csv"
    
    # Missing required field
    with pytest.raises(ValueError, match="Missing required column"):
        log_result({"appliance": "fridge"}, file_path=str(results_file))
        
    # Invalid column
    valid_data = {
        "appliance": "fridge", "condition": "S1", "pv_level": 0.25, "ev_level": "none",
        "voltage_level": "none", "severity_index": "low", "seed": 1,
        "disturbance_realisation": 1, "training_mode": "clean", "preprocessing": "none",
        "on_threshold": 10.0, "on_state_prevalence": 0.5, "f1": 0.9, "mae": 10.5,
        "energy_accuracy": 0.95, "anr": 0.1,
        "training_runtime_seconds": 300.0, "evaluation_runtime_seconds": 12.0,
        "total_pipeline_runtime_seconds": 312.0,
    }
    
    invalid_data = valid_data.copy()
    invalid_data["unknown_column"] = "invalid"
    
    with pytest.raises(ValueError, match="Invalid column provided: unknown_column"):
        log_result(invalid_data, file_path=str(results_file))
        
    # Valid write
    log_result(valid_data, file_path=str(results_file))
    assert os.path.exists(str(results_file))
    
    # Duplicate ID write
    with pytest.raises(ValueError, match="Duplicate experiment ID detected"):
        log_result(valid_data, file_path=str(results_file))
        
    # Append new data
    valid_data2 = valid_data.copy()
    valid_data2["seed"] = 2
    log_result(valid_data2, file_path=str(results_file))
    
    with open(str(results_file), "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert reader[0]["seed"] == "1"
        assert reader[1]["seed"] == "2"
