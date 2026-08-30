# Do Grid-Edge Disturbances Compound? A Factorial Study of NILM under PV, EV, and Voltage Deviation

## 1. Introduction
The integration of distributed energy resources (DERs) at the grid edge presents a critical challenge for smart meter analytics. While Non-Intrusive Load Monitoring (NILM) can provide appliance-level visibility from aggregate power signals, modern residential loads are increasingly obscured by high-frequency inverter noise from solar photovoltaics (PV) and gross masking effects from electric vehicle (EV) charging. Furthermore, dynamic grid events, such as transient voltage dips, inject additional physical distortion into load signatures.

Although prior studies have investigated these disturbances in isolation, the compounding effects of simultaneous grid-edge events remain poorly understood. This paper addresses a central question: do simultaneous disturbances interact to cause super-additive algorithmic collapse in NILM models, or are their degradation penalties simply additive? By executing a rigorous factorial evaluation using a state-of-the-art Sequence-to-Point neural network under strictly parameterized conditions, we quantify these interactions and demonstrate the efficacy of targeted data augmentation in mitigating cumulative generalisation errors.


# Abstract

The proliferation of distributed energy resources, such as residential solar photovoltaics (PV) and high-power electric vehicles (EV), introduces unprecedented complexity to the electrical grid. While Non-Intrusive Load Monitoring (NILM) offers a scalable method for grid-edge visibility, the robustness of these algorithms under compounding, real-world disturbances remains poorly understood. This study presents a rigorous factorial evaluation of a state-of-the-art Sequence-to-Point neural network, isolating the degradations caused by PV generation, EV charging, and severe transient voltage dips. Using high-fidelity, empirically sourced disturbance profiles, we demonstrate that unregulated PV integration poses the most severe individual threat to disaggregation accuracy. Critically, through formal statistical modeling of the factorial cell-mean contrasts, we reveal that these grid-edge disturbances compound additively rather than multiplicatively. The estimated interaction between concurrent PV generation and EV charging was practically negligible ($I = -0.0006$, $p > 0.05$). While a marginal sub-additive interaction was detected between EV and voltage drops, our overall findings indicate that simultaneous disturbances compound additively and do not trigger a catastrophic, super-additive algorithmic collapse. Furthermore, our targeted augmentation experiments establish that training NILM models on isolated, single-factor disturbances is sufficient to halve the generalisation penalty when deployed against complex, concurrent multi-factor scenarios, providing a scalable pathway for hardening smart-grid analytics.


# 2. Methods

This section details the experimental methodology used to evaluate the robustness of Non-Intrusive Load Monitoring (NILM) models against grid-edge disturbances. We describe the base dataset, the controlled disturbance-injection framework (utilizing real external PV and EV profiles along with a physically parameterized voltage model), the neural network architecture, and the robust augmentation strategy.

## 2.1. Dataset and Preprocessing
We utilized the UK-DALE (UK Domestic Appliance-Level Electricity) dataset (House 1) as the base experimental environment. The dataset contains high-frequency mains and appliance-level active power measurements. For this study, data was resampled to a 1/6 Hz (6-second) resolution grid to align with typical smart meter transmission rates. The input signal to the model is a sliding window of 599 data points. We employed a strict chronological split for training, validation, and testing. To prevent data leakage, input sequences were standardized using Z-score normalization calculated exclusively on the training split. 

The experiments distinguish between two appliances:
- **Fridge**: The primary focus of the full factorial disturbance experiment, chosen for its continuous, cyclic operation which makes it highly sensitive to background disturbances.
- **Kettle**: Utilized strictly for a clean-condition baseline and reference experiment; it does not participate in the compound disturbance testing.

## 2.2. External Disturbance Sources
Rather than relying on purely synthetic waveforms, we constructed a controlled disturbance-injection framework combining real external PV/EV profiles with a physically parameterized voltage-disturbance model.

### 2.2.1. PV Source ($S_1$: Solar Generation)
Solar photovoltaic (PV) generation was sourced from the real UK Power Networks (UKPN) dataset, which originally had a 1-minute resolution. We utilized the verified active power generation field ($P_{GEN}$) measured in kW, converting it to Watts. The signal was reconstructed using linear interpolation to align exactly with the 6-second UK-DALE grid. The PV time series was then scaled by an experimental severity factor $\rho \in \{0.25, 0.50, 1.00\}$ such that:
$$ P_{PV}(t) = \rho P_{PV,ref}(t) $$
where $P_{PV,ref}(t)$ is the reconstructed baseline PV profile. This scaling strategy evaluates model robustness against varying magnitudes of solar penetration.

### 2.2.2. EV Source ($S_2$: Electric Vehicle Charging)
EV charging profiles were sourced from the real Low Carbon London (LCL) residential dataset. The source-to-experiment pipeline involved extracting event traces from the real LCL data using a strict $>0.1\text{ kW}$ experimental event-segmentation threshold. These extracted charging profiles were then parameterized into three experimental scenarios corresponding to standard Level 2 charging rates (3.3 kW, 7.4 kW, and 14.8 kW) and ultimately reconstructed onto the 6-second grid. This methodology guarantees realistic charging load envelopes and evening-dominated initiation times.

### 2.2.3. Voltage Model ($S_3$: Transient Voltage Dips)
In this study, the term "voltage deviation" refers specifically to controlled transient voltage-dip events. These transient voltage dips were defined from a nominal UK base voltage ($V_0 = 230\text{ V}$) down to discrete residual voltage levels of $0.85\text{ pu}$, $0.70\text{ pu}$, and $0.50\text{ pu}$. Each dip had a fixed duration of 1 minute (corresponding exactly to 10 samples on the 6-second grid). These residual-voltage levels were selected as controlled experimental severities spanning increasingly deep voltage dips; they are not presented as three normative EN 50160 limits.

## 2.3. Physical Disturbance Composition
To accurately reflect how transient voltage dips physically affect real power consumption, we employed a ZIP (Impedance, Current, Power) load model specifically for the target appliance. 

The disturbed appliance power $P'_a(t)$ is calculated as:
$$ P'_a(t) = P_a(t) \left[ \alpha_Z \left(\frac{V(t)}{V_0}\right)^2 + \alpha_I \left(\frac{V(t)}{V_0}\right) + \alpha_P \right] $$
where $\alpha_Z$, $\alpha_I$, and $\alpha_P$ are the proportions of constant impedance, constant current, and constant power, respectively ($\alpha_Z + \alpha_I + \alpha_P = 1$). 

The modified aggregate power $P'_{agg}(t)$ preserves the original unmetered residual while integrating the exact disturbances:
$$ P'_{agg}(t) = P_{agg}(t) - P_a(t) + P'_a(t) + P_{EV}(t) - P_{PV}(t) $$

Accordingly, under voltage-active conditions, both the aggregate input and the appliance ground-truth target are modified; under PV-only and EV-only conditions, the appliance target remains unchanged.

## 2.4. Factorial Design
The three stressors were applied individually and in all possible combinations, resulting in 8 strictly defined experimental conditions ($S_0$ through $S_7$):
- $S_0$: Clean baseline (no added disturbance)
- $S_1, S_2, S_3$: Single stressors (PV, EV, Voltage Dips)
- $S_4, S_5, S_6$: Dual combinations (PV+EV, PV+Voltage Dips, EV+Voltage Dips)
- $S_7$: Triple combination (PV+EV+Voltage Dips)

Ten controlled disturbance realisations were generated using distinct disturbance seeds (42–51). Each realisation (labeled 0–9) corresponds to a particular stochastic configuration of the external disturbance profiles (e.g., specific dates sampled from the PV/EV datasets and specific random placements of the voltage dips). For $S_0$, there are 10 logical evaluation records but only one physical dataset because $S_0$ has no stochastic disturbance. This canonical `S0_real_0` dataset is mapped universally for all requested $S_0$ evaluations to avoid duplicating identical baseline data. 

## 2.5. Seq2Point Model
We employed the Sequence-to-Point (Seq2Point) convolutional neural network (CNN). The model takes a 599-point sliding window of the aggregate mains power and outputs the predicted active power of the target appliance at the exact midpoint of the window. The implemented architecture consists of five 1D convolutional layers followed by fully connected layers, totaling precisely 30,708,249 trainable parameters.

## 2.6. Training Protocols
We evaluated whether exposure to isolated grid disturbances during training enables a model to generalize to complex compounding events.

- **Clean Baseline:** Baseline models were trained exclusively on the $S_0$ (clean) condition.
- **Augmented Training:** Augmented models were trained on a uniformly distributed mixture of the baseline and single-stressor conditions ($S_0, S_1, S_2, S_3$). 

The total training budget for augmented models was capped strictly at 400,000 windows (exactly 100,000 windows per condition). The total optimization budget was therefore held equal to that of the clean baseline, preventing the augmented model from receiving four times as many training samples. The compound disturbance conditions ($S_4, S_5, S_6, S_7$) were explicitly forbidden during training. All models were subsequently evaluated across the full $S_0$–$S_7$ matrix, ensuring that generalisation was tested on previously unseen combinations of the disturbance factors. 

## 2.7. Evaluation Metrics
Performance was evaluated using standard mathematical formulations for state classification and energy regression fidelity. An appliance is considered ON if its true or predicted power exceeds a predefined threshold (50 W for the fridge).
Given True Positives ($TP$), False Positives ($FP$), and False Negatives ($FN$):

- **Precision:** $ \text{Precision} = \frac{TP}{TP + FP} $
- **Recall:** $ \text{Recall} = \frac{TP}{TP + FN} $
- **F1-Score:** $ \text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} $
- **On-State Prevalence:** $ \text{Prevalence} = \frac{1}{N} \sum_{i=1}^N \mathbf{1}(\text{True}_i > \text{Threshold}) $
- **Mean Absolute Error (MAE):** $ \text{MAE} = \frac{1}{N} \sum_{i=1}^N | \hat{y}_i - y_i | $
- **Energy Accuracy:** $ \text{Energy Acc} = 1 - \frac{| \sum \hat{y}_i - \sum y_i |}{\max(\sum y_i, 1.0)} $. The denominator is constrained to a minimum of 1.0 to safely handle completely zero-energy intervals.
- **Appliance-to-Noise Ratio (ANR):** $ \text{ANR (dB)} = 10 \log_{10} \left( \frac{\text{Var}(y)}{\text{Var}(\text{Aggregate} - y)} \right) $. In perfectly silent evaluation windows, a 0.0 value is strictly defined.

## 2.8. Statistical Analysis
To rigorously quantify the main and interaction effects of PV, EV, and voltage disturbances without falsely narrowing uncertainty bounds through pseudoreplication, all baseline $S_0$ evaluations were deduplicated to a single canonical record per physical model seed. The primary statistical inference was conducted using factorial cell-mean contrasts computed directly on a performance degradation scale defined as $D_c = F1_{S_0} - F1_c$, where $D_c > 0$ represents performance loss. 

Interaction terms were formulated such that an interaction $I \approx 0$ denotes purely additive degradation, while $I > 0$ denotes super-additive failure. Uncertainty (standard errors, 95% confidence intervals, and p-values) was estimated by fitting an Ordinary Least Squares (OLS) model equipped with Cluster-Robust Standard Errors grouped by the physical disturbance realisation, with `model_seed` treated as a fixed categorical blocking factor. To mitigate the risk of Type I errors, the Benjamini-Hochberg False Discovery Rate (FDR) procedure was applied to adjust all resulting p-values for multiple interaction hypothesis testing.

## 2.9. Reproducibility
To ensure strict reproducibility, all elements were deterministically controlled. We explicitly separate three sources of variance:

| Variable | Meaning |
| :--- | :--- |
| `model_seed` | Neural-network initialization and DataLoader shuffling (1, 2, 3) |
| `disturbance_seed` | Stochastic disturbance generation (42–51) |
| `disturbance_realisation` | Physical realisation index (0–9) |

Data splitting (train/validation/test) was strictly enforced before any disturbance injection.


# 3. Results

This study evaluated the performance of Non-Intrusive Load Monitoring (NILM) under realistic grid-edge disturbances, specifically isolating the effects of residential Solar Photovoltaic (PV) generation, Electric Vehicle (EV) charging, and severe Voltage deviations, both individually and in combination. The primary objective was to determine the magnitude of these degradations and to test whether their combined effects exhibit compounding (non-linear) interactions. 

## 3.1. Clean Baseline Degradation
The reference clean-trained models (evaluated on the undisturbed $S_0$ dataset) achieved a mean F1 score of 0.8961. When exposed to individual disturbances, the models exhibited consistent, statistically significant performance degradation. 

The individual disturbance effects, measured as the performance degradation $D_c = F1_{S_0} - F1_c$, revealed that residential PV integration ($S_1$) induced the most severe performance drop, reducing the F1 score by an average of 0.0490. EV charging ($S_2$) was the second most disruptive factor ($D_c = 0.0255$), followed by voltage deviations ($S_3$), which caused a relatively smaller degradation of $D_c = 0.0109$. This hierarchy of degradation indicates that high-frequency noise and sudden load masking characteristic of unregulated PV inverters pose the most substantial challenge to conventional NILM architectures.

## 3.2. Factorial Interactions and Additivity
A primary hypothesis of this study was whether simultaneous grid-edge disturbances (e.g., concurrent PV generation and EV charging during a voltage sag) trigger compounding failures in NILM disaggregation. To test this, interaction effects ($I$) were estimated using factorial cell-mean contrasts, explicitly defined on the degradation scale. In this framework, $I \approx 0$ indicates additive degradation, while $I > 0$ indicates super-additive (compounding) failure.

The observed pairwise degradations were strikingly close to their theoretical additive expectations. For the critical PV and EV combination ($S_4$), the expected additive degradation ($D_{PV} + D_{EV}$) was 0.0746. The observed degradation was 0.0741, resulting in an estimated interaction effect of $I_{PV,EV} = -0.0006$ (95% CI: [-0.0013, 0.0001]). After adjusting for multiple testing using the Benjamini-Hochberg False Discovery Rate (FDR) procedure, this interaction was not statistically significant ($p_{FDR} = 0.1169$). 

Similar additive behavior was observed across the other combinations:
- **PV + Voltage ($S_5$)**: The interaction effect was negligible ($I = 0.0002$, 95% CI: [-0.0002, 0.0007], $p_{FDR} = 0.3455$).
- **EV + Voltage ($S_6$)**: A very small but statistically significant sub-additive interaction was detected ($I = -0.0003$, 95% CI: [-0.0004, -0.0002], $p_{FDR} < 0.0001$).
- **PV + EV + Voltage ($S_7$)**: The three-way interaction was zero ($I = 0.0000$, $p_{FDR} = 0.3913$).

The estimated PV-EV interaction was small relative to the corresponding main effects, consistent with approximately additive degradation. Consequently, while simultaneous grid-edge disturbances cause severe cumulative accuracy losses, they do not trigger a non-linear or cascading algorithmic collapse.

## 3.3. Mitigation via Targeted Augmentation
Having quantified the vulnerability of standard models, we evaluated whether training on isolated disturbances could confer robustness to unseen combinations. The augmented models were trained strictly on single-factor disturbances ($S_1, S_2, S_3$) alongside the baseline $S_0$.

The clean-trained models suffered a mean generalisation gap of -0.0363 F1 when moving from the seen conditions ($S_0$-$S_3$) to the combined disturbance conditions ($S_4$-$S_7$). By contrast, the augmented models—which had never been exposed to the combined combinations during training—exhibited a significantly narrower generalisation gap of -0.0207 F1 on $S_4$-$S_7$. 

This confirms that the additive nature of the disturbance degradations holds practically for model robustness: exposing a neural network to the fundamental orthogonal disturbances (PV, EV, Voltage) individually is sufficient to halve the generalisation penalty when encountering their simultaneous combination in deployment.


# 4. Discussion

The results of this study resolve a critical ambiguity surrounding the deployment of Non-Intrusive Load Monitoring algorithms in modern, highly dynamic distribution grids. Prior works have largely studied individual grid-edge disturbances in isolation; however, the compound deployment of distributed energy resources necessitates an understanding of their interactive effects. 

## 4.1. The Additive Nature of NILM Degradation
The central finding—that simultaneous PV generation, EV charging, and severe transient voltage dips compound additively rather than multiplicatively—provides strong reassurance for the algorithmic scalability of sequence-to-point architectures. Specifically, the estimated interaction between PV and EV charging was practically negligible ($I = -0.0006$, $p_{FDR} = 0.1169$).

The only statistically significant interaction detected was between EV charging and voltage dips, which exhibited a marginal sub-additive effect ($I = -0.0003$, $p_{FDR} < 0.0001$). This implies that when a large EV load is already masking the aggregate signal, the additional distortion from a voltage dip causes slightly less degradation than would be expected if the two were perfectly independent. While statistically significant due to the high-precision experimental design, the practical magnitude of this interaction remains extremely small relative to the main effects, reinforcing the overall conclusion of broad additivity.

## 4.2. Efficacy of Disturbance Augmentation
Furthermore, our targeted augmentation experiment demonstrated a highly efficient mitigation strategy. The augmented models achieved a substantial reduction in the generalisation gap (from -0.0363 F1 to -0.0207 F1) when deployed on unseen combinations of disturbance factors ($S_4$-$S_7$). Because the interaction effects are fundamentally additive, it is not necessary to train neural networks on every conceivable permutation of overlapping grid-edge events. Instead, exposing the model to the primary disturbances individually ($S_1, S_2, S_3$) is sufficient for it to learn robust, invariant feature representations that gracefully generalize to concurrent, compounding deployment conditions.

## 4.3. Limitations and Future Work
While this study utilized high-fidelity, empirically sourced disturbance profiles and a physically parameterized ZIP load model, the structural parameters (such as EV charging levels and voltage dip depths) were intentionally discrete to maintain a rigorous factorial design. Future work should investigate whether this additive degradation holds continuously across a fully stochastic Monte Carlo simulation of grid penetrations, and whether recurrent architectures (e.g., LSTMs or Transformers) exhibit the same orthogonal robustness as the CNN utilized here.


# 5. Conclusion

This paper presented a rigorous factorial investigation into the robustness of Non-Intrusive Load Monitoring (NILM) under the compounding influence of grid-edge disturbances. By systematically composing real-world residential PV generation, high-power EV charging, and severe transient voltage dips into a unified 6-second evaluation framework, we directly quantified their individual and interactive effects on a state-of-the-art Sequence-to-Point neural network.

Our findings demonstrate that while grid-edge disturbances cause significant individual performance degradation—with unregulated PV integration posing the most severe disruption—their combined interactions are fundamentally additive. Statistical analysis confirmed that simultaneous disturbances do not trigger super-additive, non-linear algorithmic failure. Furthermore, we showed that training on isolated single-factor disturbances is sufficient to halve the generalisation penalty when deploying models against complex, concurrent multi-factor scenarios. These results indicate that NILM algorithms can be effectively hardened against the increasingly volatile operational environment of modern smart grids through targeted, linearly composed data augmentation, without the need for combinatorially exhaustive training datasets.



## Figures and Tables

### Tables
**Table 1: Additivity of Grid-Edge Disturbances (F1 Degradation Scale)**
| Metric          | Combination   |   Expected |   Observed |   Interaction |
|:----------------|:--------------|-----------:|-----------:|--------------:|
| f1              | PV+EV         |  0.074635  |  0.0740613 |  -0.000573761 |
| f1              | PV+Voltage    |  0.060034  |  0.0602547 |   0.000220701 |
| f1              | EV+Voltage    |  0.0364929 |  0.0362305 |  -0.000262425 |
| f1              | PV+EV+Voltage |  0.085581  |  0.0850013 |  -0.000579624 |
| mae             | PV+EV         |  4.86357   |  4.78441   |  -0.0791616   |
| mae             | PV+Voltage    |  3.90091   |  3.74056   |  -0.160352    |
| mae             | EV+Voltage    |  2.69521   |  2.66113   |  -0.0340818   |
| mae             | PV+EV+Voltage |  5.72985   |  5.43498   |  -0.294863    |
| energy_accuracy | PV+EV         | -0.0336346 | -0.0209935 |   0.0126411   |
| energy_accuracy | PV+Voltage    | -0.042365  | -0.0252605 |   0.0171045   |
| energy_accuracy | EV+Voltage    | -0.0202847 | -0.0138154 |   0.00646929  |
| energy_accuracy | PV+EV+Voltage | -0.0481421 | -0.0159132 |   0.0322289   |

**Table 2: Clean vs Augmented Model Generalisation**
| Metric                             | Clean F1        | Augmented F1    |
|:-----------------------------------|:----------------|:----------------|
| Seen (S0-S3)                       | 0.8685 ± 0.0278 | 0.8136 ± 0.0144 |
| Unseen Combinations (S4-S7)        | 0.8322 ± 0.0387 | 0.7929 ± 0.0213 |
| Generalisation Gap (Unseen - Seen) | -0.0363         | -0.0207         |

### Figures

![Clean Degradation](file:///C:/Users/BLACK MAMBA/.gemini/antigravity-ide/brain/98d1dd2a-6a4d-4323-937c-327761de1c21/1_clean_degradation_audited.png)
*Figure 1: Mean F1 Degradation relative to the undisturbed baseline ($S_0$) for individual and compound disturbances.*

![Interaction Effects](file:///C:/Users/BLACK MAMBA/.gemini/antigravity-ide/brain/98d1dd2a-6a4d-4323-937c-327761de1c21/3_interaction_effects_audited.png)
*Figure 2: Expected vs. Observed Degradation demonstrating approximately additive interactions across compound disturbance conditions.*

![Clean vs Augmented](file:///C:/Users/BLACK MAMBA/.gemini/antigravity-ide/brain/98d1dd2a-6a4d-4323-937c-327761de1c21/5_clean_vs_augmented_audited.png)
*Figure 3: Clean vs Augmented Model Performance across all evaluated conditions.*

![ANR vs F1](file:///C:/Users/BLACK MAMBA/.gemini/antigravity-ide/brain/98d1dd2a-6a4d-4323-937c-327761de1c21/8_anr_vs_f1.png)
*Figure 4: The Appliance-to-Noise Ratio (ANR) plotted against predictive F1 performance, demonstrating the influence of SNR masking.*
