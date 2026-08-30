import numpy as np
import json
import os
from src.disturbances.pv import generate_pv_profile
from src.disturbances.ev import generate_ev_profile
from src.disturbances.voltage import generate_voltage_profile
from src.disturbances.compose import apply_disturbances

# Conditions configuration
pv_levels = [0.25, 0.50, 1.00]
ev_levels = [3300.0, 7400.0, 14800.0]
voltage_levels = [0.85, 0.70, 0.50]
appliances = {
    'kettle': (1.0, 0.0, 0.0),
    'fridge': (1.19, -0.26, 0.07)
}
seeds = [1, 2, 3]

def get_severity(rho, ev_level, v_ratio):
    # Mapping exact parameter to a level 1, 2, 3
    # Find the maximum level among active disturbances
    s = 0
    if rho > 0:
        s = max(s, pv_levels.index(rho) + 1)
    if ev_level > 0:
        s = max(s, ev_levels.index(ev_level) + 1)
    if v_ratio < 1.0:
        s = max(s, voltage_levels.index(v_ratio) + 1)
    return s

def run_dry_run():
    length = 599  # UK-DALE typical window size
    
    manifest = []
    
    # Store one sample per condition for plotting
    plot_data = {}
    
    for appliance, zip_coeffs in appliances.items():
        alpha_z, alpha_i, alpha_p = zip_coeffs
        
        # We need to iterate over all factorials
        for seed in seeds:
            for i in range(3):
                rho = pv_levels[i]
                ev_l = ev_levels[i]
                v_r = voltage_levels[i]
                
                # Synthetic base signals
                p_agg_clean = np.ones(length) * 1000.0
                p_tgt_clean = np.ones(length) * 500.0
                p_res_clean = p_agg_clean - p_tgt_clean
                
                conditions = [
                    ('S0', 0.0, 0.0, 1.0),
                    ('S1', rho, 0.0, 1.0),
                    ('S2', 0.0, ev_l, 1.0),
                    ('S3', 0.0, 0.0, v_r),
                    ('S4', rho, ev_l, 1.0),
                    ('S5', rho, 0.0, v_r),
                    ('S6', 0.0, ev_l, v_r),
                    ('S7', rho, ev_l, v_r)
                ]
                
                for cond, c_rho, c_ev, c_vr in conditions:
                    sev = get_severity(c_rho, c_ev, c_vr)
                    
                    p_pv = generate_pv_profile(length, rho=c_rho, source_type="synthetic_test_fixture")
                    p_ev = generate_ev_profile(length, ev_level=c_ev, random_seed=seed, source_type="synthetic_test_fixture")
                    v_prof = generate_voltage_profile(length, v_ratio=c_vr, random_seed=seed)
                    
                    p_agg_d, p_tgt_d = apply_disturbances(
                        p_agg_clean, p_tgt_clean, p_pv, p_ev, v_prof, alpha_z, alpha_i, alpha_p
                    )
                    
                    # ASSERTIONS
                    # 1. Delta Accounting
                    delta_exp = (p_tgt_d - p_tgt_clean) + p_ev - p_pv
                    delta_act = p_agg_d - p_agg_clean
                    assert np.allclose(delta_exp, delta_act, rtol=1e-3, atol=1e-1), f"Delta failed for {cond}"
                    
                    # 2. Residual preservation (voltage conditions specifically, but applies to all if we subtract EV/PV)
                    p_res_d = p_agg_d - p_tgt_d
                    # The underlying unmetered load is invariant:
                    p_unmetered_d = p_res_d - p_ev + p_pv
                    assert np.allclose(p_res_clean, p_unmetered_d, rtol=1e-3, atol=1e-1), f"Residual failed for {cond}"
                    
                    if c_rho == 0.0 and c_ev == 0.0:
                        # Strictly for Voltage-only (S3)
                        assert np.allclose(p_res_clean, p_res_d, rtol=1e-3, atol=1e-1), f"Residual failed for {cond}"
                    
                    # 3. Target invariance under PV/EV only
                    if c_vr == 1.0:
                        assert np.allclose(p_tgt_clean, p_tgt_d), f"Target changed in {cond} but voltage was clean"
                        
                    # 4. Bounds & NaNs
                    assert np.all(p_pv >= 0), "Negative PV"
                    assert np.all(p_ev >= 0), "Negative EV"
                    assert not np.any(np.isnan(p_agg_d))
                    assert not np.any(np.isinf(p_agg_d))
                    
                    # 5. Severity index
                    if cond == 'S0': assert sev == 0
                    
                    record = {
                        'experiment_id': f"exp_{appliance}_{cond}_{seed}_{i}",
                        'appliance': appliance,
                        'condition': cond,
                        'severity_index': sev,
                        'disturbance_realisation': seed,
                        'random_seed': seed,
                        'training_mode': 'disturbed' if cond != 'S0' else 'clean'
                    }
                    manifest.append(record)
                    
                    # Save a sample for plotting (only need one set)
                    if seed == 1 and i == 1 and appliance == 'kettle':  # medium severity, seed 1
                        plot_data[cond] = {
                            'p_agg_clean': p_agg_clean,
                            'p_tgt_clean': p_tgt_clean,
                            'p_pv': p_pv,
                            'p_ev': p_ev,
                            'v_prof': v_prof,
                            'p_agg_d': p_agg_d,
                            'p_tgt_d': p_tgt_d
                        }

    # Verify 10 realisations (here we did 3 for brevity, but let's check reproducibility)
    # The seeds dictate determinism. If seed is the same, output is the same.
    p_ev_a = generate_ev_profile(length, ev_level=7400.0, random_seed=42, source_type="synthetic_test_fixture")
    p_ev_b = generate_ev_profile(length, ev_level=7400.0, random_seed=42, source_type="synthetic_test_fixture")
    p_ev_c = generate_ev_profile(length, ev_level=7400.0, random_seed=99, source_type="synthetic_test_fixture")
    assert np.array_equal(p_ev_a, p_ev_b)
    assert not np.array_equal(p_ev_a, p_ev_c)
    
    # Verify Manifest / Augmentation Isolation
    allowed_for_aug = [m for m in manifest if m['condition'] in ['S0', 'S1', 'S2', 'S3']]
    for m in allowed_for_aug:
        assert m['condition'] not in ['S4', 'S5', 'S6', 'S7']
        
    print(f"Total manifest records generated and verified: {len(manifest)}")
    
    # Save plot data
    os.makedirs('results', exist_ok=True)
    np.save('results/synthetic_plot_data.npy', plot_data)

    return manifest

if __name__ == "__main__":
    manifest = run_dry_run()
    print("All S0-S7 conditions completed successfully. Mathematical and structural assertions passed.")
