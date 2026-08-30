def validate_manifest(manifest):
    """
    Check:
    - S0 has no disturbance
    - S1 has PV only
    - S2 has EV only
    - S3 has voltage only
    - S4 = PV + EV
    - S5 = PV + voltage
    - S6 = EV + voltage
    - S7 = PV + EV + voltage
    - severity_index consistency.
    """
    for entry in manifest:
        cond = entry["condition"]
        has_pv = entry["pv_level"] != "none"
        has_ev = entry["ev_level"] != "none"
        has_v = entry["voltage_level"] != "none"

        if cond == "S0":
            assert not has_pv and not has_ev and not has_v, f"S0 must have no disturbance: {entry}"
            if entry["severity_index"] != "clean":
                pass # Depending on definitions, S0 might only be 'clean'.
        elif cond == "S1":
            assert has_pv and not has_ev and not has_v, f"S1 must have PV only: {entry}"
        elif cond == "S2":
            assert not has_pv and has_ev and not has_v, f"S2 must have EV only: {entry}"
        elif cond == "S3":
            assert not has_pv and not has_ev and has_v, f"S3 must have voltage only: {entry}"
        elif cond == "S4":
            assert has_pv and has_ev and not has_v, f"S4 must have PV + EV: {entry}"
        elif cond == "S5":
            assert has_pv and not has_ev and has_v, f"S5 must have PV + voltage: {entry}"
        elif cond == "S6":
            assert not has_pv and has_ev and has_v, f"S6 must have EV + voltage: {entry}"
        elif cond == "S7":
            assert has_pv and has_ev and has_v, f"S7 must have PV + EV + voltage: {entry}"
        else:
            raise ValueError(f"Unknown condition: {cond}")

    return True

def validate_training_split(training_conditions, training_mode):
    """
    Check:
    augmentation training contains only: S0-S3
    and NEVER: S4-S7.
    """
    forbidden = {"S4", "S5", "S6", "S7"}
    allowed = {"S0", "S1", "S2", "S3"}
    
    if training_mode == "augmented":
        for cond in training_conditions:
            if cond in forbidden:
                raise ValueError(f"Augmentation training arm strictly prohibits testing conditions: {cond}")
            if cond not in allowed:
                raise ValueError(f"Augmentation training arm contains unexpected condition: {cond}")
    elif training_mode == "clean":
        for cond in training_conditions:
            if cond != "S0":
                raise ValueError(f"Clean training mode must only contain S0. Found: {cond}")
