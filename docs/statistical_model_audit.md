# Statistical Model Audit

## 1. S0 Canonical Handling
- Physical S0 datasets expected: 1
- Logical S0 evaluations: 30
- Unique S0 metric values (Seed 1-3): 6
S0 was deduplicated to 3 canonical records for inferential analysis, preventing artificial narrowing of confidence intervals via pseudoreplication.

## 2. Experimental Unit & Random Structure
- **Experimental Unit**: The logical evaluation record for each specific condition and physical data realisation.
- **Fixed Effects**: PV, EV, Voltage, and their interactions, plus `model_seed` treated as a fixed categorical block (since it only has 3 levels, a random intercept is unstable).
- **Clustering**: Uncertainty (Standard Errors and Confidence Intervals) is estimated using Cluster-Robust Standard Errors grouped by `disturbance_realisation`. This appropriately handles the correlation structure of models evaluated on the same physical underlying realisations.

## 3. Degradation & Additivity (F1 Metric)
- **PV+EV**: Expected $D_c = 0.0746$, Observed $D_c = 0.0741$, Interaction $I = -0.0006$.
- **PV+Voltage**: Expected $D_c = 0.0600$, Observed $D_c = 0.0603$, Interaction $I = 0.0002$.
- **EV+Voltage**: Expected $D_c = 0.0365$, Observed $D_c = 0.0362$, Interaction $I = -0.0003$.
- **PV+EV+Voltage**: Expected $D_c = 0.0856$, Observed $D_c = 0.0850$, Interaction $I = -0.0006$.

## 4. Interaction Significance (F1)
- **PVxEV**: $I = -0.0006$ (95% CI: [-0.0013, 0.0001]), p_FDR = 0.1169 (Not Significant)
- **PVxV**: $I = 0.0002$ (95% CI: [-0.0002, 0.0007]), p_FDR = 0.3455 (Not Significant)
- **EVxV**: $I = -0.0003$ (95% CI: [-0.0004, -0.0002]), p_FDR = 0.0000 (Significant)
- **PVxEVxV**: $I = 0.0000$ (95% CI: [-0.0000, 0.0001]), p_FDR = 0.3913 (Not Significant)

## 5. Multiple Testing
Benjamini-Hochberg FDR correction was applied across all 12 interaction hypotheses (4 interactions x 3 metrics) to adjust raw p-values.
