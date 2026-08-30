import os
import pandas as pd

def check_results_exist(results_path="results/results.csv"):
    if not os.path.exists(results_path) or os.path.getsize(results_path) == 0:
        return False
    df = pd.read_csv(results_path)
    if len(df) == 0:
        return False
    return True

def generate_table_1_spec():
    print("Table 1 — dataset/disturbance specification")
    if not check_results_exist():
        print("DATA PENDING")
        return
    # TODO: table logic

def generate_table_2_thresholds():
    print("Table 2 — appliance thresholds/prevalence")
    if not check_results_exist():
        print("DATA PENDING")
        return
    # TODO: table logic

def generate_table_3_baseline():
    print("Table 3 — baseline replication")
    if not check_results_exist():
        print("DATA PENDING")
        return
    # TODO: table logic

def generate_table_4_main_results():
    print("Table 4 — main results")
    if not check_results_exist():
        print("DATA PENDING")
        return
    # TODO: table logic

def generate_table_5_interaction():
    print("Table 5 — interaction model")
    if not check_results_exist():
        print("DATA PENDING")
        return
    # TODO: table logic
