# Factorial Evaluation of NILM under Grid-Edge Disturbances

This repository contains the source code, experimental protocols, statistical analysis, and manuscript for our study on the robustness of Non-Intrusive Load Monitoring (NILM) algorithms under compounding grid-edge disturbances.

## Research Question
**Do grid-edge PV, EV, and voltage disturbances compound in NILM?**
The proliferation of distributed energy resources introduces unprecedented complexity to the electrical grid. This research investigates whether simultaneous grid-edge disturbances trigger catastrophic, super-additive algorithmic collapse in Sequence-to-Point neural networks, or whether they compound additively.

## Project Overview
This study utilizes a rigorous full-factorial evaluation framework to assess the robustness of energy disaggregation models under complex, overlapping residential power anomalies. We evaluated 3 model seeds across 10 empirical disturbance realisations.

## Dataset Sources and Availability
*Note: Raw datasets and generated large arrays are not included in this repository. Users must obtain them from the original data providers and comply with their respective access and licensing conditions.*

1. **UK-DALE**: Source for clean residential aggregate and sub-metered appliance power signatures (House 1).
2. **UK Power Networks PV**: Source for empirical residential solar photovoltaic (PV) generation profiles.
3. **Low Carbon London EV**: Source for real-world electric vehicle (EV) charging profiles.

Please refer to `PROTOCOL.md` and the data preparation scripts for acquisition and pre-processing instructions.

## Experimental Design
We utilize a full factorial design isolating three primary grid-edge disturbances (PV, EV, Voltage):
- **$S_0$**: Clean (Undisturbed Baseline)
- **$S_1$**: PV Integration
- **$S_2$**: EV Charging
- **$S_3$**: Severe Voltage Dips
- **$S_4$**: PV + EV
- **$S_5$**: PV + Voltage
- **$S_6$**: EV + Voltage
- **$S_7$**: PV + EV + Voltage

### Fridge Factorial Experiment
The primary target appliance for this study is the residential fridge. The experimental matrix consists of 10 empirically sourced disturbance realisations per condition ($S_1-S_7$), alongside the canonical deduplicated $S_0$ baseline, across 3 independent model training seeds (seeds 1-3) and disturbance assignment seeds (seeds 42-51).

### Neural Architecture and Training Protocol
- **Architecture**: Sequence-to-Point (Seq2Point) Convolutional Neural Network.
- **Training Budget**: 400,000 windows per model.
- **Protocol 1 (Clean Training)**: Trained exclusively on $S_0$, evaluated zero-shot on $S_0-S_7$.
- **Protocol 2 (Augmented Training)**: Trained on $S_0 + S_1 + S_2 + S_3$, evaluated zero-shot on the unseen combinations $S_4-S_7$.

### Evaluation Metrics
Model performance is quantified using:
- **F1 Score** (Primary disaggregation accuracy)
- **Mean Absolute Error (MAE)** (Reconstruction fidelity)
- **Energy Accuracy** (Total consumption tracking)

## Reproducibility and Usage

### How to Run the Analysis
1. Clone this repository and install dependencies using `pip install -r requirements.txt`.
2. Ensure you have obtained and pre-processed the raw datasets (detailed in `PROTOCOL.md`).
3. Execute `scripts/run_fridge_clean_evals.py` to regenerate the evaluations.
4. Execute `scripts/analyze_phase_s_audited.py` to reproduce the formal statistical models.

### How to Reproduce Reported Figures/Tables
- All canonical metrics are stored in `results/results.csv`.
- Run `src/analysis/tables.py` and `src/analysis/figures.py` to regenerate the manuscript artifacts.

## Results Summary and Statistical Analysis
1. **Hierarchy of Disturbance**: Unregulated PV integration poses the most severe individual threat to disaggregation accuracy, followed by EV charging, and then voltage dips.
2. **Additive Nature**: Simultaneous grid-edge disturbances compound additively rather than multiplicatively. The estimated interaction between concurrent PV generation and EV charging was practically negligible ($I = -0.0006$).
3. **Mitigation**: Training models on isolated, single-factor disturbances ($S_1-S_3$) is sufficient to halve the generalisation penalty when deploying against unseen, concurrent multi-factor scenarios ($S_4-S_7$).

## Limitations
This study utilized high-fidelity, empirically sourced disturbance profiles and a physically parameterized ZIP load model; however, the structural parameters (such as EV charging levels and voltage dip depths) were intentionally discrete to maintain a rigorous factorial design. Future work should investigate whether this additive degradation holds continuously across a fully stochastic Monte Carlo simulation of grid penetrations.
