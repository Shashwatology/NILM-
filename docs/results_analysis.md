# Results Analysis

## Data Audit
All 480 expected factorial evaluations for the fridge appliance were successfully validated.

## Additivity Test
- **PV+EV**: Expected -0.0745, Observed -0.0740, Interaction 0.0005
- **PV+V**: Expected -0.0599, Observed -0.0602, Interaction -0.0003
- **EV+V**: Expected -0.0364, Observed -0.0362, Interaction 0.0002
- **PV+EV+V**: Expected -0.0854, Observed -0.0850, Interaction 0.0005

## Generalisation
|    | Metric                             | Clean F1        | Augmented F1    |
|---:|:-----------------------------------|:----------------|:----------------|
|  0 | Seen (S0-S3)                       | 0.8747 ± 0.0273 | 0.8169 ± 0.0143 |
|  1 | Unseen Combinations (S4-S7)        | 0.8322 ± 0.0387 | 0.7929 ± 0.0213 |
|  2 | Generalisation Gap (Unseen - Seen) | -0.0425         | -0.0241         |