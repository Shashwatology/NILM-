import os
import pandas as pd

def check_results_exist(results_path="results/results.csv"):
    if not os.path.exists(results_path) or os.path.getsize(results_path) == 0:
        return False
    # Check if it has actual data rows (beyond header)
    df = pd.read_csv(results_path)
    if len(df) == 0:
        return False
    return True

def plot_interaction():
    if not check_results_exist():
        print("NO EXPERIMENTAL DATA AVAILABLE")
        return
    # TODO: plot logic
    pass

def plot_f1_vs_severity():
    if not check_results_exist():
        print("NO EXPERIMENTAL DATA AVAILABLE")
        return
    # TODO: plot logic
    pass

def plot_appliance_scenario_heatmap():
    if not check_results_exist():
        print("NO EXPERIMENTAL DATA AVAILABLE")
        return
    # TODO: plot logic
    pass

def plot_clean_vs_augmented():
    if not check_results_exist():
        print("NO EXPERIMENTAL DATA AVAILABLE")
        return
    # TODO: plot logic
    pass

def plot_anr_vs_f1():
    if not check_results_exist():
        print("NO EXPERIMENTAL DATA AVAILABLE")
        return
    # TODO: plot logic
    pass
