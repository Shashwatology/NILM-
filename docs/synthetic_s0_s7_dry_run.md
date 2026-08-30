# Phase P: Synthetic S0-S7 Dry Run

## Overview
This document records the successful execution of the synthetic S0-S7 dry run. The purpose of this run was to prove the end-to-end execution, mathematical accounting, and metadata generation of the complete factorial structure without consuming actual UK-DALE data or excessive disk space.

## Dry Run Status: ✅ PASS

### Verification Summary

1. **S0-S7 Outputs:** 
   Successfully generated combinations for Kettle and Fridge across all $\rho$, EV levels, voltage ratios, and seeds. A total of 144 valid synthetic manifest records were generated.

2. **Accounting & Mathematics:**
   - **Aggregate Accounting:** Mathematically verified using `np.allclose(delta_actual, delta_expected)`.
   - **Residual Preservation:** Verified that for voltage events, the underlying unmetered residual load is completely preserved.
   - **Target Modification:** ZIP targets correctly responded only to voltage events; S1 and S2 EV/PV-only conditions left the clean target strictly unmodified.

3. **Data Integrity:**
   - **NaN / Inf Checks:** Passed.
   - **Boundaries:** All PV and EV samples passed strictly non-negative bounding.

4. **Experimental Setup & Segregation:**
   - **Severity Indexing:** Mapped to exactly Level 1, Level 2, and Level 3 mathematically.
   - **Augmentation Leakage:** Verified that S4-S7 (complex combinations) are safely rejected from augmentation loaders, isolating them to strict generalisation evaluation.

5. **Visual Diagnostics:**
   - Diagnostic plots for S0-S7 representations generated successfully to `figures/synthetic_s0_s7_diagnostic.png`.

## Next Steps
With the mathematical framework verified end-to-end synthetically, we are cleared to proceed to **Phase Q — Real UK-DALE S0-S7 Data Generation**.
