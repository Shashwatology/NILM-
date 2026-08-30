import numpy as np
import matplotlib.pyplot as plt
import os

def plot_diagnostics():
    data = np.load('results/synthetic_plot_data.npy', allow_pickle=True).item()
    
    fig, axs = plt.subplots(3, 2, figsize=(15, 12))
    
    length = 599
    x = np.arange(length)
    
    # 1. Clean vs PV (S1)
    s1 = data['S1']
    axs[0, 0].plot(x, s1['p_agg_clean'], label='Clean Agg', color='blue', alpha=0.5)
    axs[0, 0].plot(x, s1['p_agg_d'], label='Disturbed Agg (-PV)', color='green', alpha=0.8)
    axs[0, 0].plot(x, s1['p_pv'], label='PV Injection', color='orange', linestyle='--')
    axs[0, 0].set_title('Clean vs PV (S1)')
    axs[0, 0].legend()
    
    # 2. Clean vs EV (S2)
    s2 = data['S2']
    axs[0, 1].plot(x, s2['p_agg_clean'], label='Clean Agg', color='blue', alpha=0.5)
    axs[0, 1].plot(x, s2['p_agg_d'], label='Disturbed Agg (+EV)', color='red', alpha=0.8)
    axs[0, 1].plot(x, s2['p_ev'], label='EV Injection', color='purple', linestyle='--')
    axs[0, 1].set_title('Clean vs EV (S2)')
    axs[0, 1].legend()
    
    # 3. Voltage Profile (S3)
    s3 = data['S3']
    axs[1, 0].plot(x, s3['v_prof'], color='magenta')
    axs[1, 0].set_title('Voltage Dip Profile (S3)')
    axs[1, 0].set_ylim(0, 250)
    
    # 4. Target Modification (S3)
    axs[1, 1].plot(x, s3['p_tgt_clean'], label='Clean Target', color='blue', alpha=0.5)
    axs[1, 1].plot(x, s3['p_tgt_d'], label='Disturbed Target', color='brown', alpha=0.8)
    axs[1, 1].set_title('Clean vs Voltage-Disturbed Target (S3)')
    axs[1, 1].legend()
    
    # 5. S0-S7 Aggregate Comparison
    axs[2, 0].plot(x, data['S0']['p_agg_d'], label='S0 Clean')
    axs[2, 0].plot(x, data['S4']['p_agg_d'], label='S4 (PV+EV)', alpha=0.6)
    axs[2, 0].plot(x, data['S7']['p_agg_d'], label='S7 (PV+EV+V)', alpha=0.6)
    axs[2, 0].set_title('S0, S4, S7 Aggregate Comparison')
    axs[2, 0].legend()
    
    # 6. Severity Progression (Synthetic representation)
    # Just show PV injection levels for severity 1, 2, 3
    # using a simple bar or scatter
    axs[2, 1].bar(['Sev 1', 'Sev 2', 'Sev 3'], [0.25, 0.50, 1.00], color='orange')
    axs[2, 1].set_title('Severity Progression (PV Rho)')
    
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/synthetic_s0_s7_diagnostic.png', dpi=150)
    print("Diagnostic plot saved to figures/synthetic_s0_s7_diagnostic.png")

if __name__ == "__main__":
    plot_diagnostics()
