# Phase O: Disturbance Injector Validation

## Overview
This document records the successful validation of the mathematically frozen disturbance protocol on synthetic signals, isolating the injector logic from the UK-DALE data pipeline.

## Validation Status: ✅ PASS (13/13 Tests)

All 13 validation criteria have passed using a strict synthetic test suite (`pytest`).

### Component 1: PV Injector
- Verified $P_{PV} \ge 0$ under all conditions.
- Verified strictly monotonic scaling of reference profile by $\rho \in \{0.25, 0.50, 1.00\}$.
- **TEST FIXTURE ENFORCEMENT:** Strict `source_type="synthetic_test_fixture"` enforced to prevent synthetic generation logic from leaking into the experimental pipeline.

### Component 2: EV Injector
- Verified constant power addition (CC model) for $3300$ W, $7400$ W, and $2 \times 7400$ W.
- Verified exactly calculated energy integrals corresponding to the power rating and duration.
- Verified deterministic event placement using random seeds.
- **TEST FIXTURE ENFORCEMENT:** Strict `source_type="synthetic_test_fixture"` enforced.

### Component 3: Voltage Injector
- Verified default $V_0 = 230$ V.
- Verified transient dip injection matches precise duration: exactly 1 minute ($10$ samples at $6$ seconds/sample).
- Verified correct application of absolute limits and scaling:
  - $0.85 \times 230 = 195.5$ V
  - $0.70 \times 230 = 161.0$ V
  - $0.50 \times 230 = 115.0$ V

### Component 4: ZIP Model
- Changed default $V_0$ to $230$ V to align with modern UK harmonized standards.
- Enforced strict validation: $\alpha_Z + \alpha_I + \alpha_P = 1.0$.
- Verified kettle $(1,0,0)$ maps strictly to $\left(\frac{V}{V_0}\right)^2$.
- Verified fridge $(1.19, -0.26, 0.07)$ matches literature derivations for voltage deviations.

### Component 5: Composition & Residual Accounting
- Verified unmetered residual is fully preserved when $V$ drops. (The appliance power drops, aggregate drops equally; unmetered is invariant).
- Verified the core mathematical delta accounting:
  $$P_{agg\_disturbed} - P_{agg\_clean} = (P_{target\_disturbed} - P_{target\_clean}) + P_{EV} - P_{PV}$$
  This is proven via `np.allclose(delta_actual, delta_expected)`.

### Component 6: Experimental Rigour
- **Augmentation Leakage:** Verified that the severity manifest properly filters out S4-S7, isolating training augmentations to S0-S3 only.
- **Reproducibility:** Byte-level determinism confirmed via strict seed injection.
- **Edge Cases:** Zeros, NaN injection handling, and invalid penetration/voltage levels correctly raise `ValueError`.

## Next Steps
Proceed to Phase P (Synthetic S0-S7 Dry Run).
