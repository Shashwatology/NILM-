import pandas as pd
import os

if os.path.exists('results/results.csv'):
    df = pd.read_csv('results/results.csv')
    kettle = df[df['appliance'] == 'kettle']
    print("Kettle models in results.csv:")
    print(kettle[['seed', 'training_mode', 'condition']].drop_duplicates())
else:
    print("No results.csv")
