import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_loss(log_file, output_file):
    if not os.path.exists(log_file):
        print(f"File not found: {log_file}")
        return
        
    df = pd.read_csv(log_file)
    epochs = df['epoch']
    train_loss = df['train_loss']
    val_loss = df['val_loss']
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Train Loss', marker='o')
    plt.plot(epochs, val_loss, label='Validation Loss', marker='s')
    
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {output_file}")

if __name__ == '__main__':
    plot_loss('checkpoints/training_log.csv', 'figures/fridge_clean_seed1_loss_curve.png')
