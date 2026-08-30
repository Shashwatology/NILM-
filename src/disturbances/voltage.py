import numpy as np

def generate_voltage_profile(length, v_ratio=1.0, random_seed=None):
    """
    V0 = 230 V
    V = ratio * 230
    Event lasts exactly 1 minute at 6-second resolution = 10 samples.
    """
    v0 = 230.0
    v_profile = np.full(length, v0)
    
    if v_ratio == 1.0:
        return v_profile
        
    valid_ratios = [0.85, 0.70, 0.50]
    if v_ratio not in valid_ratios:
        raise ValueError(f"Invalid voltage ratio: {v_ratio}")
        
    if random_seed is not None:
        np.random.seed(random_seed)
        
    duration = 10 # 1 minute at 6s intervals
    
    if length < duration:
        start = 0
        duration = length
    else:
        start = np.random.randint(0, length - duration + 1)
        
    v_profile[start:start+duration] = v_ratio * v0
    
    return v_profile
