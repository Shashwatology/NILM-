import numpy as np
import pytest
from src.disturbances.zip_model import apply_zip

def test_zip_model_coefficients():
    # Test 4 - ZIP model
    power = np.array([1000.0])
    
    # Kettle at V/V0 = 1
    p_kettle_1 = apply_zip(power, 230.0, 1.0, 0.0, 0.0, v0=230.0)
    assert np.isclose(p_kettle_1, power)
    
    # Kettle at V/V0 = 0.5
    p_kettle_05 = apply_zip(power, 115.0, 1.0, 0.0, 0.0, v0=230.0)
    assert np.isclose(p_kettle_05, power * 0.25)
    
    # Fridge
    # 1.19 * (0.85)^2 - 0.26 * 0.85 + 0.07 = 1.19 * 0.7225 - 0.221 + 0.07 = 0.859775 - 0.221 + 0.07 = 0.708775
    p_fridge = apply_zip(power, 230.0 * 0.85, 1.19, -0.26, 0.07, v0=230.0)
    assert np.isclose(p_fridge, 1000.0 * 0.708775)
    
def test_zip_model_invalid_coeffs():
    power = np.array([1000.0])
    # sum != 1
    with pytest.raises(ValueError):
        apply_zip(power, 230.0, 1.0, 1.0, 1.0)
        
    # NaN
    with pytest.raises(ValueError):
        apply_zip(power, 230.0, np.nan, 0, 0)
        
def test_residual_preservation():
    # Test 5 - Residual preservation
    from src.disturbances.compose import apply_disturbances
    length = 10
    p_agg_clean = np.ones(length) * 1000.0
    p_tgt_clean = np.ones(length) * 400.0
    residual_clean = p_agg_clean - p_tgt_clean
    
    v_prof = np.full(length, 230.0 * 0.5) # 50% dip
    p_agg_d, p_tgt_d = apply_disturbances(p_agg_clean, p_tgt_clean, np.zeros(length), np.zeros(length), v_prof, 1.0, 0.0, 0.0)
    
    residual_disturbed = p_agg_d - p_tgt_d
    assert np.allclose(residual_clean, residual_disturbed)
