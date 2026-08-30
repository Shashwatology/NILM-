import numpy as np
import pytest
from src.disturbances.pv import generate_pv_profile
from src.disturbances.ev import generate_ev_profile
from src.disturbances.voltage import generate_voltage_profile
from src.disturbances.compose import apply_disturbances, validate_disturbance_delta

def test_pv_injector():
    # Test 1 - PV Injector
    length = 100
    # Test rho scaling is monotonic
    pv_0 = generate_pv_profile(length, rho=0.0, source_type="synthetic_test_fixture")
    pv_25 = generate_pv_profile(length, rho=0.25, source_type="synthetic_test_fixture")
    pv_50 = generate_pv_profile(length, rho=0.50, source_type="synthetic_test_fixture")
    pv_100 = generate_pv_profile(length, rho=1.00, source_type="synthetic_test_fixture")
    
    assert np.all(pv_25 >= 0), "PV must be >= 0"
    assert np.sum(pv_0) == 0
    assert np.sum(pv_25) < np.sum(pv_50) < np.sum(pv_100)
    assert np.allclose(pv_50 * 2, pv_100)

def test_ev_injector():
    # Test 2 - EV Injector
    length = 100
    ev_0 = generate_ev_profile(length, ev_level=0.0, source_type="synthetic_test_fixture")
    assert np.sum(ev_0) == 0
    
    # 3.3 kW
    ev_3300 = generate_ev_profile(length, ev_level=3300.0, random_seed=42, source_type="synthetic_test_fixture")
    duration = max(1, length // 5)
    # integral check (energy)
    assert np.isclose(np.sum(ev_3300), 3300.0 * duration)
    
    # Check deterministic behavior
    ev_3300_b = generate_ev_profile(length, ev_level=3300.0, random_seed=42, source_type="synthetic_test_fixture")
    assert np.array_equal(ev_3300, ev_3300_b)
    
    ev_3300_diff = generate_ev_profile(length, ev_level=3300.0, random_seed=99, source_type="synthetic_test_fixture")
    assert not np.array_equal(ev_3300, ev_3300_diff)

def test_voltage_injector():
    # Test 3 - Voltage Injector
    length = 100
    v0 = 230.0
    v_clean = generate_voltage_profile(length, v_ratio=1.0)
    assert np.all(v_clean == v0)
    
    v_dip = generate_voltage_profile(length, v_ratio=0.85, random_seed=42)
    assert np.sum(v_dip == 195.5) == 10  # exactly 1 minute at 6s res, absolute voltage 0.85 * 230 = 195.5
    assert np.sum(v_dip == v0) == length - 10
    
    v_dip_70 = generate_voltage_profile(length, v_ratio=0.70, random_seed=42)
    assert np.sum(v_dip_70 == 161.0) == 10
    
    v_dip_50 = generate_voltage_profile(length, v_ratio=0.50, random_seed=42)
    assert np.sum(v_dip_50 == 115.0) == 10
    
def test_aggregate_delta_accounting():
    # Test 6 & 7 - Composition order & delta accounting
    length = 100
    p_agg_clean = np.ones(length) * 500.0
    p_target_clean = np.ones(length) * 200.0
    
    # S1 (PV only)
    p_pv = generate_pv_profile(length, rho=0.25, source_type="synthetic_test_fixture")
    p_ev = np.zeros(length)
    v_prof = np.full(length, 230.0)
    
    p_agg_d, p_tgt_d = apply_disturbances(p_agg_clean, p_target_clean, p_pv, p_ev, v_prof, 1,0,0)
    assert np.allclose(p_agg_d, p_agg_clean - p_pv)
    assert np.allclose(p_tgt_d, p_target_clean)
    
    # S2 (EV only)
    p_pv = np.zeros(length)
    p_ev = generate_ev_profile(length, ev_level=3300.0, source_type="synthetic_test_fixture")
    p_agg_d, p_tgt_d = apply_disturbances(p_agg_clean, p_target_clean, p_pv, p_ev, v_prof, 1,0,0)
    assert np.allclose(p_agg_d, p_agg_clean + p_ev)
    
    # S7 (PV + EV + Voltage)
    p_pv = generate_pv_profile(length, rho=0.50, source_type="synthetic_test_fixture")
    p_ev = generate_ev_profile(length, ev_level=7400.0, source_type="synthetic_test_fixture")
    v_prof = generate_voltage_profile(length, v_ratio=0.50)
    p_agg_d, p_tgt_d = apply_disturbances(p_agg_clean, p_target_clean, p_pv, p_ev, v_prof, 1,0,0)
    
    # validation happens implicitly via apply_disturbances calling validate_disturbance_delta
    # We can also explicitly check that the target was modified correctly (0.50^2 = 0.25 for resistive)
    assert np.any(p_tgt_d < p_target_clean)

def test_edge_cases():
    # Test 12 - Edge cases
    length = 50
    # Zero power
    p_agg = np.zeros(length)
    p_tgt = np.zeros(length)
    v_prof = np.full(length, 230.0)
    p_agg_d, p_tgt_d = apply_disturbances(p_agg, p_tgt, np.zeros(length), np.zeros(length), v_prof, 1,0,0)
    assert np.all(p_agg_d == 0)
    
    # Missing / Invalid ratio
    with pytest.raises(ValueError):
        generate_voltage_profile(length, v_ratio=0.99)
        
    with pytest.raises(ValueError):
        generate_ev_profile(length, ev_level=5000.0, source_type="synthetic_test_fixture")
        
    with pytest.raises(ValueError):
        generate_pv_profile(length, rho=0.1, source_type="synthetic_test_fixture")
        
    # Source type enforcement
    with pytest.raises(ValueError):
        generate_pv_profile(length, rho=1.0)
        
    with pytest.raises(ValueError):
        generate_ev_profile(length, ev_level=3300.0)

def test_reproducibility():
    # Test 13 - Reproducibility
    length = 100
    p_pv_1 = generate_pv_profile(length, rho=0.50, source_type="synthetic_test_fixture")
    p_pv_2 = generate_pv_profile(length, rho=0.50, source_type="synthetic_test_fixture")
    assert np.array_equal(p_pv_1, p_pv_2)
    
    p_ev_1 = generate_ev_profile(length, ev_level=7400.0, random_seed=123, source_type="synthetic_test_fixture")
    p_ev_2 = generate_ev_profile(length, ev_level=7400.0, random_seed=123, source_type="synthetic_test_fixture")
    assert np.array_equal(p_ev_1, p_ev_2)
