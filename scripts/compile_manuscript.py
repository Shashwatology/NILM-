import os
import shutil
import pandas as pd

conv_id = "98d1dd2a-6a4d-4323-937c-327761de1c21"
brain_dir = f"C:\\Users\\BLACK MAMBA\\.gemini\\antigravity-ide\\brain\\{conv_id}"

# Copy images
img_files = [
    "1_clean_degradation_audited.png",
    "2_main_effects_audited.png",
    "3_interaction_effects_audited.png",
    "5_clean_vs_augmented_audited.png",
    "8_anr_vs_f1.png"
]
for img in img_files:
    src = os.path.join("figures", "final", img)
    dst = os.path.join(brain_dir, img)
    if os.path.exists(src):
        shutil.copy(src, dst)

# Read manuscript parts
parts = []
def read_part(name):
    path = os.path.join(brain_dir, name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""

title_intro = """# Do Grid-Edge Disturbances Compound? A Factorial Study of NILM under PV, EV, and Voltage Deviation

## 1. Introduction
The integration of distributed energy resources (DERs) at the grid edge presents a critical challenge for smart meter analytics. While Non-Intrusive Load Monitoring (NILM) can provide appliance-level visibility from aggregate power signals, modern residential loads are increasingly obscured by high-frequency inverter noise from solar photovoltaics (PV) and gross masking effects from electric vehicle (EV) charging. Furthermore, dynamic grid events, such as transient voltage dips, inject additional physical distortion into load signatures.

Although prior studies have investigated these disturbances in isolation, the compounding effects of simultaneous grid-edge events remain poorly understood. This paper addresses a central question: do simultaneous disturbances interact to cause super-additive algorithmic collapse in NILM models, or are their degradation penalties simply additive? By executing a rigorous factorial evaluation using a state-of-the-art Sequence-to-Point neural network under strictly parameterized conditions, we quantify these interactions and demonstrate the efficacy of targeted data augmentation in mitigating cumulative generalisation errors.
"""

abstract = read_part("manuscript_abstract.md")
methods = read_part("manuscript_methods.md")
results = read_part("manuscript_results.md")
discussion = read_part("manuscript_discussion.md")
conclusion = read_part("manuscript_conclusion.md")

# Convert CSVs to markdown tables
def df_to_md(csv_path):
    if not os.path.exists(csv_path):
        return ""
    df = pd.read_csv(csv_path)
    return df.to_markdown(index=False)

tab_clean = df_to_md("results/tables/Table_2_Clean_Baseline.csv").replace("Â±", "±")
tab_additivity = df_to_md("results/tables/Table_3_Additivity.csv").replace("Â±", "±")
tab_comparison = df_to_md("results/model_comparison.csv").replace("Â±", "±")

img1_path = os.path.join(brain_dir, '1_clean_degradation_audited.png').replace('\\', '/')
img2_path = os.path.join(brain_dir, '3_interaction_effects_audited.png').replace('\\', '/')
img3_path = os.path.join(brain_dir, '5_clean_vs_augmented_audited.png').replace('\\', '/')
img4_path = os.path.join(brain_dir, '8_anr_vs_f1.png').replace('\\', '/')

figures_section = f"""
## Figures and Tables

### Tables
**Table 1: Additivity of Grid-Edge Disturbances (F1 Degradation Scale)**
{tab_additivity}

**Table 2: Clean vs Augmented Model Generalisation**
{tab_comparison}

### Figures

![Clean Degradation](file:///{img1_path})
*Figure 1: Mean F1 Degradation relative to the undisturbed baseline ($S_0$) for individual and compound disturbances.*

![Interaction Effects](file:///{img2_path})
*Figure 2: Expected vs. Observed Degradation demonstrating approximately additive interactions across compound disturbance conditions.*

![Clean vs Augmented](file:///{img3_path})
*Figure 3: Clean vs Augmented Model Performance across all evaluated conditions.*

![ANR vs F1](file:///{img4_path})
*Figure 4: The Appliance-to-Noise Ratio (ANR) plotted against predictive F1 performance, demonstrating the influence of SNR masking.*
"""


final_text = f"{title_intro}\n\n{abstract}\n\n{methods}\n\n{results}\n\n{discussion}\n\n{conclusion}\n\n{figures_section}"

# Write to manuscript_final.md
with open(os.path.join(brain_dir, "manuscript_final.md"), "w", encoding="utf-8") as f:
    f.write(final_text)

# Also write to docs/manuscript_final.md
with open("docs/manuscript_final.md", "w", encoding="utf-8") as f:
    f.write(final_text)

print("Manuscript compiled successfully!")
