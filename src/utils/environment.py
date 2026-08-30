import sys
import platform
import os
import json

def get_environment_info():
    """
    Automatically record hardware and software configuration.
    """
    info = {
        "python_version": sys.version,
        "os": platform.platform(),
        "cpu": platform.processor(),
    }
    
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    except ImportError:
        info["ram_gb"] = "TODO: psutil not installed"

    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda if torch.cuda.is_available() else "N/A"
        info["cuda_available"] = torch.cuda.is_available()
        
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_memory_mb"] = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        else:
            info["gpu_name"] = "N/A"
            info["gpu_total_memory_mb"] = "N/A"
            
    except ImportError:
        info["pytorch_version"] = "TODO: PyTorch not installed"
        info["cuda_version"] = "N/A"

    return info

def log_environment(file_path="results/environment.json"):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    info = get_environment_info()
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)
