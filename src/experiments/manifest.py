import itertools

def generate_manifest():
    """
    Generate the exact planned experiment matrix for the factorial study.
    Core conditions:
    S0 = clean
    S1 = PV
    S2 = EV
    S3 = Voltage
    S4 = PV + EV
    S5 = PV + Voltage
    S6 = EV + Voltage
    S7 = PV + EV + Voltage
    """
    conditions = [
        ("S0", False, False, False),
        ("S1", True, False, False),
        ("S2", False, True, False),
        ("S3", False, False, True),
        ("S4", True, True, False),
        ("S5", True, False, True),
        ("S6", False, True, True),
        ("S7", True, True, True),
    ]

    # Required combinations:
    # We must have PV level, EV level, voltage level, severity index, etc.
    # SOURCE-VERIFICATION-REQUIRED: exact voltage severity parameters
    # We will use placeholders ("SOURCE-VERIFICATION-REQUIRED: ...") for unknown scientific levels.
    
    # We will just generate the skeleton space
    training_modes = ["clean", "augmented"]
    preprocessing_modes = ["none", "dwt", "smoothing"]
    severities = ["clean", "low", "moderate", "high"]
    seeds = [1, 2, 3]
    disturbance_realisations = [1, 2, 3]
    
    # Severity mapping
    pv_map = {"clean": "none", "low": 0.25, "moderate": 0.50, "high": 1.00}
    ev_map = {"clean": "none", "low": "3.3 kW", "moderate": "7.4 kW", "high": "7.4 kW x 2 sessions/day"}
    voltage_map = {"clean": "none", "low": "SOURCE-VERIFICATION-REQUIRED: verified voltage severity parameters", 
                   "moderate": "SOURCE-VERIFICATION-REQUIRED: verified voltage severity parameters", 
                   "high": "SOURCE-VERIFICATION-REQUIRED: verified voltage severity parameters"}
    
    manifest = []
    
    for (cond_name, has_pv, has_ev, has_v), train_mode, preproc, severity, seed, real in itertools.product(
        conditions, training_modes, preprocessing_modes, severities, seeds, disturbance_realisations
    ):
        # Constraints: S0 severity is 'clean' by definition. Others shouldn't be 'clean'.
        if cond_name == "S0" and severity != "clean":
            continue
        if cond_name != "S0" and severity == "clean":
            continue
            
        # The prompt says: "Validate that the augmentation arm NEVER contains S4-S7 in its training set."
        # This is verified at DataLoader creation time via Guard B.

        pv_level = pv_map[severity] if has_pv and severity != "clean" else "none"
        ev_level = ev_map[severity] if has_ev and severity != "clean" else "none"
        voltage_level = voltage_map[severity] if has_v and severity != "clean" else "none"

        entry = {
            "condition": cond_name,
            "pv_level": pv_level,
            "ev_level": ev_level,
            "voltage_level": voltage_level,
            "severity_index": severity,
            "training_mode": train_mode,
            "preprocessing": preproc,
            "seed": seed,
            "disturbance_realisation": real
        }
        manifest.append(entry)
        
    return manifest

def check_augmentation_leakage(training_conditions):
    """
    Fails immediately if a forbidden training/test combination is detected.
    Validate that the augmentation arm NEVER contains S4-S7 in its training set.
    """
    forbidden = {"S4", "S5", "S6", "S7"}
    for cond in training_conditions:
        if cond in forbidden:
            raise ValueError(f"Scientific Safety Violation: Augmentation training set must not contain {cond}")
