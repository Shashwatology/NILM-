import os
import torch

def save_checkpoint(model_state, optimizer_state, epoch, seed, configuration, best_validation_loss, is_best, checkpoint_dir="checkpoints"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    state = {
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "epoch": epoch,
        "seed": seed,
        "configuration": configuration,
        "best_validation_loss": best_validation_loss
    }
    
    # Do not overwrite checkpoints from different seeds.
    latest_path = os.path.join(checkpoint_dir, f"latest_seed_{seed}.pt")
    torch.save(state, latest_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, f"best_seed_{seed}.pt")
        torch.save(state, best_path)

def load_checkpoint(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Checkpoint not found at {file_path}")
    state = torch.load(file_path, map_location="cpu")
    
    # Validation
    required_keys = ["model_state", "optimizer_state", "epoch", "seed", "configuration", "best_validation_loss"]
    for k in required_keys:
        if k not in state:
            raise ValueError(f"Checkpoint is missing required state key: {k}")
            
    return state
