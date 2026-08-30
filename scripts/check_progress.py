import pandas as pd
import os

if os.path.exists('results/results.csv'):
    df = pd.read_csv('results/results.csv')
    df = df[(df['appliance'] == 'fridge') & (df['training_mode'] == 'augmented')]
    
    col = 'requested_evaluation_realisation' if 'requested_evaluation_realisation' in df.columns else 'disturbance_realisation'
    models = df.groupby(['seed', col]).size().reset_index(name='counts')
    completed = models[models['counts'] >= 8]
    
    print(f"Total augmented evaluations: {len(df)}")
    print(f"Fully completed models: {len(completed)}")
    print(completed)
