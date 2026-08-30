import numpy as np

def apply_zip(power, voltage, alpha_z, alpha_i, alpha_p, v0=230.0):
    """
    P'_a(t) = P_a(t) * [
        alpha_Z * (V(t)/V0)^2
        + alpha_I * (V(t)/V0)
        + alpha_P
    ]
    """
    # Strict validation of coefficients
    if not isinstance(alpha_z, (int, float)) or not isinstance(alpha_i, (int, float)) or not isinstance(alpha_p, (int, float)):
        raise ValueError("ZIP coefficients must be numeric.")
        
    if not np.isfinite(alpha_z) or not np.isfinite(alpha_i) or not np.isfinite(alpha_p):
        raise ValueError("ZIP coefficients cannot be NaN or Inf.")
        
    coef_sum = alpha_z + alpha_i + alpha_p
    if not np.isclose(coef_sum, 1.0, rtol=1e-5):
        raise ValueError(f"ZIP coefficients must sum to 1. Got sum: {coef_sum}")

    voltage_ratio = voltage / v0
    scaling_factor = (alpha_z * (voltage_ratio ** 2)) + (alpha_i * voltage_ratio) + alpha_p
    
    return power * scaling_factor
