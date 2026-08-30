import random
import os
import numpy as np

def set_seed(seed):
    """
    Implement deterministic seed setup for Python, NumPy, PyTorch, CUDA.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Do not claim strict deterministic CUDA execution if performance settings make that impossible.
            # Report actual settings instead of blindly enforcing cuDNN determinism.
            # torch.backends.cudnn.deterministic = True
            # torch.backends.cudnn.benchmark = False
            print("NOTE: Seed set for PyTorch/CUDA. cudnn.deterministic is NOT enforced to avoid performance hits.")
    except ImportError:
        print("PyTorch not installed. Skipping PyTorch seeding.")
