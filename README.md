# Factorial Evaluation of NILM under Grid-Edge Disturbances

[![NILM Verification CI](https://github.com/Shashwatology/NILM-/actions/workflows/ci.yml/badge.svg)](https://github.com/Shashwatology/NILM-/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Seq2Point-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Research Question:** "Do grid-edge PV, EV, and voltage disturbances compound in NILM?"

**Study Snapshot:**
- **Dataset**: UK-DALE House 1
- **Focus**: Fridge primary factorial experiment (Kettle as clean-reference)
- **Model**: Seq2Point CNN (30,708,249 parameters)
- **Resolution**: 6-second temporal grid, 599-point input window
- **Scale**: 3 model seeds × 10 disturbance realisations
- **Design**: Full $S_0-S_7$ factorial design

---

## 📊 Experimental Design

```mermaid
graph TD
    S0["S0 (Clean Baseline)"]
    
    subgraph Single Disturbances
        S1["S1 (PV)"]
        S2["S2 (EV)"]
        S3["S3 (Voltage)"]
    end
    
    subgraph "Pairwise Interactions (Unseen)"
        S4["S4 (PV + EV)"]
        S5["S5 (PV + Voltage)"]
        S6["S6 (EV + Voltage)"]
    end
    
    subgraph "Three-way Interaction (Unseen)"
        S7["S7 (PV + EV + Voltage)"]
    end

    S0 --> S1
    S0 --> S2
    S0 --> S3
    
    S1 --> S4
    S2 --> S4
    S1 --> S5
    S3 --> S5
    S2 --> S6
    S3 --> S6
    
    S4 --> S7
    S5 --> S7
    S6 --> S7

    style S4 fill:#f9d0c4,stroke:#333,stroke-width:2px
    style S5 fill:#f9d0c4,stroke:#333,stroke-width:2px
    style S6 fill:#f9d0c4,stroke:#333,stroke-width:2px
    style S7 fill:#f9d0c4,stroke:#333,stroke-width:2px
```

*Note: In the Augmented Training protocol, $S_4-S_7$ (marked in red) are strictly held out as unseen combinations of disturbance factors to test zero-shot compounding generalisation.*

---

## 🔬 Methodology

- **Dataset**: UK-DALE House 1
- **Preprocessing**: 6-second temporal grid, 599-point sliding window, chronological train/validation/test split, training-only normalization.
- **PV Disturbance**: Real UK Power Networks source (P_GEN field, kW → W), 1-minute to 6-second linear reconstruction. Severities $\rho$ = 0.25, 0.50, 1.00.
- **EV Disturbance**: Real Low Carbon London source, 10-minute resolution, event segmentation >0.1 kW, controlled 3.3, 7.4, 14.8 kW scenarios (zero-order hold).
- **Voltage Disturbance**: Nominal 230 V, transient dips (0.85 / 0.70 / 0.50 pu), 1-minute duration.
- **ZIP Load Parameters**: 
  - Fridge: 1.19, -0.26, 0.07
  - Kettle: 1.0, 0.0, 0.0
- **Model Architecture**: Seq2Point, 599-point input, 5 convolutional layers, fully connected layers, 30,708,249 trainable parameters.
- **Augmentation Budget**: $S_0+S_1+S_2+S_3$, 400,000 total windows (100,000 per condition). $S_4-S_7$ excluded from training.

---

## 📈 Key Results

### Clean Fridge Baseline
The baseline $S_0$ disaggregation performance is:
**F1 Score: 0.8961 ± 0.0084**

### Individual Disturbance Degradation
When introducing isolated disturbances to the clean model, the performance degradation ($D_c = F_1(S_0) - F_1(c)$) is:
- **PV ($S_1$)**: $D_{S1} = 0.0490$
- **EV ($S_2$)**: $D_{S2} = 0.0255$
- **Voltage ($S_3$)**: $D_{S3} = 0.0109$

### Factorial Interactions (Compounding Additivity)
Do the disturbances trigger catastrophic algorithmic collapse when combined? Our mixed-effects analysis demonstrates they behave **additively**:

| Interaction | Expected Degradation | Observed Degradation | Interaction Effect ($I$) |
| :--- | :--- | :--- | :--- |
| **PV × EV** | -0.0745 | -0.0740 | +0.0005 |
| **PV × Voltage** | -0.0599 | -0.0602 | -0.0003 |
| **EV × Voltage** | -0.0364 | -0.0362 | +0.0002 |
| **PV × EV × Voltage** | -0.0854 | -0.0850 | +0.0005 |

*Note: Interaction effects are practically negligible, confirming that grid-edge disturbances compound additively rather than multiplicatively.*

### Augmentation Generalisation
Training models on isolated disturbances ($S_1-S_3$) significantly reduces the generalisation gap when deployed against unseen combinations ($S_4-S_7$).

- **Clean Seen ($S_0-S_3$)**: 0.8747
- **Clean Unseen ($S_4-S_7$)**: 0.8322
- **Clean Gap**: **-0.0425**

- **Augmented Seen ($S_0-S_3$)**: 0.8169
- **Augmented Unseen ($S_4-S_7$)**: 0.7929
- **Augmented Gap**: **-0.0241** (Gap reduced by ~43%)

---

## 🖼️ Results and Figures

![Clean Degradation](figures/final/1_clean_degradation_audited.png)
*Figure 1: F1 score degradation of clean-trained models exposed to single and combined grid-edge disturbances.*

![Main Effects](figures/final/2_main_effects_audited.png)
*Figure 2: Marginal main effects of PV, EV, and Voltage disturbances.*

![Interaction Effects](figures/final/3_interaction_effects_audited.png)
*Figure 3: Interaction effects showing the observed additivity of concurrent disturbances.*

![Clean vs Augmented](figures/final/5_clean_vs_augmented_audited.png)
*Figure 4: Generalisation gap closure via single-factor augmented training.*

![ANR vs F1](figures/final/8_anr_vs_f1.png)
*Figure 5: Relationship between Additive Noise Ratio (ANR) and model F1 performance.*

---

## 🗄️ Results Tables
For raw evaluation data, please refer to the following canonical audited tables:
- [Table 1: Clean Baseline Performance](results/tables/Table_2_Clean_Baseline.csv)
- [Table 2: Additivity / Interaction Results](results/tables/Table_3_Additivity.csv)
- [Table 3: Factorial Mixed-Effects](results/tables/Table_3_Factorial_Effects.csv)
- [Table 4: Clean vs Augmented Summary](results/tables/Table_4_Clean_vs_Augmented.csv)

---

## 📄 Manuscript
The complete findings, discussion, and literature context are documented in the final manuscript.
- [Final Manuscript (Markdown)](docs/manuscript_final.md)
- [Final Manuscript (HTML/PDF Source)](docs/manuscript_final.html)

---

## 🔄 Reproducibility & Quickstart

### Installation

```bash
git clone https://github.com/Shashwatology/NILM-.git
cd NILM-
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

Install dependencies (choose CUDA 12.1 or CPU-only PyTorch):

```bash
# Option A: Full pinned CUDA 12.1 environment
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# Option B: Lightweight CPU verification environment
pip install numpy pandas scipy matplotlib seaborn statsmodels tabulate pytest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Run Tests & Synthetic $S_0\text{–}S_7$ Dry Run (No External Data Required)

Verify the disturbance injectors (PV, EV, Voltage), ZIP load models, residual-power conservation, augmentation isolation, and dataloader contracts:

```bash
# Run full pytest suite
PYTHONPATH=. python -m pytest tests/ -v

# Run synthetic S0-S7 factorial dry run
PYTHONPATH=. python -m src.experiments.synthetic_dry_run
```

### Experimental Seeds & Canonical Baseline
- **Model Seeds**: 1, 2, 3
- **Disturbance Assignment Seeds**: 42-51
- **Disturbance Realisations**: 0-9

*Note: The undisturbed $S_0$ baseline is physically stored once as the canonical `S0_real_0` dataset, as the clean UK-DALE aggregate is identical across all noise realisations. The 10 logical $S_0$ evaluations in the results matrix represent repeated paired samples against this canonical baseline, not 10 separate physical datasets.*

---

## 📂 Data Availability
**Raw datasets are NOT included in this repository due to size, access, and licensing constraints.**
This repository contains the code, experimental configurations, tests, generated metadata, canonical result matrices, and the final manuscript. 

To reproduce the study from scratch, you must obtain the following external datasets from their original sources:
1. UK-DALE (House 1)
2. UK Power Networks LCNF (PV generation)
3. Low Carbon London (EV charging)

---

## 🏗️ Repository Structure
- `configs/`: Pipeline configuration files.
- `docs/`: Manuscript drafts, QA pilot reports, and methodology documentation.
- `figures/`: Diagnostic and final publication-quality figures.
- `manuscript/`: LaTeX structures for the final paper package.
- `references/`: BibTeX files and literature verification.
- `results/`: **Canonical audited CSV and JSON outputs**. No raw arrays are stored here.
- `scripts/`: Executable runners, analysis, and data-pipeline scripts.
- `src/`: Core Python modules (training, disturbances, utilities).
- `tests/`: PyTest verification suite.

---

## ⚠️ Research Limitations
- The primary full factorial experiment is focused solely on the residential fridge, while the kettle serves only as a clean-reference validation.
- Disturbance severities (e.g., PV ratios, EV charging limits) are intentionally discretized to maintain the factorial grid.
- Voltage events are modeled purely as controlled transient dips.
- Specific generalisation conclusions are strictly bounded to the evaluated Seq2Point architecture and the UK-DALE dataset domain.
- The upsampling and reconstruction of 10-minute/1-minute external profiles into the 6-second NILM resolution relies on zero-order hold and linear interpolation modelling choices.

---

## 📜 Citation and License
**Version**: `v1.0.0-research-complete`
**Commit**: `ceab72d`

This source code is licensed under the MIT License (see [`LICENSE`](LICENSE)).

**Disclaimer Regarding Third-Party Datasets:** The MIT license applies exclusively to the source code and original artifacts contained in this repository. It does not apply to external third-party empirical datasets (UK-DALE, UK Power Networks LCNF, Low Carbon London), which users must obtain independently and use in accordance with their original licenses. Please review [`CITATION.cff`](CITATION.cff) for citing this work.
