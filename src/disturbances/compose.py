import numpy as np
from src.disturbances.zip_model import apply_zip

def validate_disturbance_delta(p_agg_clean, p_agg_disturbed, p_target_clean, p_target_disturbed, p_pv, p_ev):
    """
    delta_expected = ((P_target_disturbed - P_clean).sum(axis=1) + P_EV - P_PV)
    delta_actual = P_agg_disturbed - P_agg_clean
    """
    if p_target_clean.ndim > 1:
        target_delta = (p_target_disturbed - p_target_clean).sum(axis=1)
    else:
        target_delta = p_target_disturbed - p_target_clean

    delta_expected = target_delta + p_ev - p_pv
    delta_actual = p_agg_disturbed - p_agg_clean

    if not np.allclose(delta_actual, delta_expected, rtol=1e-3, atol=1e-1):
        raise AssertionError("Disturbance delta validation failed. Arithmetic mismatch detected.")
    
    return True

def apply_disturbances(p_agg_clean, p_target_clean, p_pv, p_ev, v_profile, alpha_z, alpha_i, alpha_p, v0=230.0):
    """
    S0-S7 Composition:
    P_target_disturbed = ZIP(P_target_clean, v_profile)
    P_agg_disturbed = P_agg_clean - P_target_clean + P_target_disturbed + P_EV - P_PV
    """
    # 1. Voltage disturbance on target appliance
    p_target_disturbed = apply_zip(p_target_clean, v_profile, alpha_z, alpha_i, alpha_p, v0)
    
    # 2. Composition (residual is preserved)
    p_agg_disturbed = p_agg_clean - p_target_clean + p_target_disturbed + p_ev - p_pv
    
    # 3. Validation
    validate_disturbance_delta(p_agg_clean, p_agg_disturbed, p_target_clean, p_target_disturbed, p_pv, p_ev)
    
    return p_agg_disturbed, p_target_disturbed

def get_severity_index(condition_name):
    """
    Helper to map logical conditions to severity index
    0 = clean
    1 = severity level 1
    2 = severity level 2
    3 = severity level 3
    """
    mapping = {
        'clean': 0,
        'sev1': 1,
        'sev2': 2,
        'sev3': 3
    }
    return mapping.get(condition_name, 0)
