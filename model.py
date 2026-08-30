"""
model.py - Seq2Point CNN Architecture for NILM

RESEARCH PROTOCOL COMPLIANT (Protocol §0, Stage 2)
Reference Architecture: Zhang et al., AAAI 2018
Input: (batch, 1, 599)
Output: (batch, 1)
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim

class Seq2Point(nn.Module):
    def __init__(self):
        super(Seq2Point, self).__init__()
        
        # Conv1d(1, 30, kernel=10, stride=1, padding='same') + ReLU
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=30, kernel_size=10, stride=1, padding="same"),
            nn.ReLU()
        )
        
        # Conv1d(30, 30, kernel=8, stride=1, padding='same') + ReLU
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=30, out_channels=30, kernel_size=8, stride=1, padding="same"),
            nn.ReLU()
        )
        
        # Conv1d(30, 40, kernel=6, stride=1, padding='same') + ReLU
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=30, out_channels=40, kernel_size=6, stride=1, padding="same"),
            nn.ReLU()
        )
        
        # Conv1d(40, 50, kernel=5, stride=1, padding='same') + ReLU
        self.conv4 = nn.Sequential(
            nn.Conv1d(in_channels=40, out_channels=50, kernel_size=5, stride=1, padding="same"),
            nn.ReLU()
        )
        
        # Conv1d(50, 50, kernel=5, stride=1, padding='same') + ReLU
        self.conv5 = nn.Sequential(
            nn.Conv1d(in_channels=50, out_channels=50, kernel_size=5, stride=1, padding="same"),
            nn.ReLU()
        )
        
        # Flatten
        self.flatten = nn.Flatten()
        
        # Linear(50 * 599, 1024) + ReLU
        self.fc1 = nn.Sequential(
            nn.Linear(50 * 599, 1024),
            nn.ReLU()
        )
        
        # Linear(1024, 1)
        self.fc2 = nn.Linear(1024, 1)

    def forward(self, x):
        if x.dim() != 3 or x.shape[1] != 1 or x.shape[2] != 599:
            raise ValueError(f"Expected input shape (batch, 1, 599), but got {x.shape}")
            
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

def main():
    print("============================================================")
    print("Seq2Point SELF-TEST")
    print("============================================================")
    
    print(f"PyTorch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU name: {gpu_name}")
        print(f"Total GPU VRAM: {vram_total:.2f} GB")
    
    # 3. Instantiate Seq2Point
    model = Seq2Point()
    
    # Parameter count
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nArchitecture: Seq2Point")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Total parameters: {total_params:,}")
    
    # 4. Create a random tensor (CPU Test)
    x_cpu = torch.randn(4, 1, 599)
    print(f"\n--- CPU Test ---")
    print(f"Input shape: {tuple(x_cpu.shape)}")
    
    # 5. Run a forward pass
    try:
        out_cpu = model(x_cpu)
        print(f"Output shape: {tuple(out_cpu.shape)}")
        assert out_cpu.shape == (4, 1), f"Expected shape (4, 1), got {out_cpu.shape}"
        
        # 8. Run one backward pass using a dummy scalar loss
        loss = out_cpu.mean()
        loss.backward()
        
        # Verify gradients
        has_grads = all(p.grad is not None for p in model.parameters() if p.requires_grad)
        finite_grads = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        finite_out = torch.isfinite(out_cpu).all()
        
        if not (has_grads and finite_grads and finite_out):
            print("MODEL STATUS: FAIL - NaN/Inf detected or missing gradients")
            sys.exit(1)
            
        print("CPU forward: PASS")
        print("CPU backward: PASS")
        print("NaN/Inf check: PASS")
        
    except Exception as e:
        print(f"MODEL STATUS: FAIL - CPU test exception: {e}")
        sys.exit(1)
        
    # GPU Memory Test
    largest_batch = None
    peak_mem = None
    
    if cuda_available:
        print(f"\n--- GPU Memory Test ---")
        model = model.cuda()
        
        test_batches = [128, 64, 32, 16, 8, 4]
        
        for batch_size in test_batches:
            try:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
                
                x_gpu = torch.randn(batch_size, 1, 599, device="cuda")
                
                # Forward
                out_gpu = model(x_gpu)
                
                # Backward
                loss = out_gpu.mean()
                loss.backward()
                
                allocated = torch.cuda.memory_allocated() / (1024**2)
                peak_allocated = torch.cuda.max_memory_allocated() / (1024**2)
                reserved = torch.cuda.memory_reserved() / (1024**2)
                
                largest_batch = batch_size
                peak_mem = peak_allocated
                
                print(f"Batch size {batch_size} SUCCESS")
                print(f"  Allocated: {allocated:.2f} MB")
                print(f"  Peak Allocated: {peak_allocated:.2f} MB")
                print(f"  Reserved: {reserved:.2f} MB")
                break
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"Batch size {batch_size} OOM, trying smaller...")
                    torch.cuda.empty_cache()
                else:
                    print(f"MODEL STATUS: FAIL - GPU test exception: {e}")
                    sys.exit(1)
                    
    print("\n============================================================")
    print("PHASE:")
    print("Stage 2 — model.py")
    print("\nSTATUS:")
    print("PASS")
    print("\nFile created:")
    print("model.py")
    print("\nArchitecture:")
    print("Seq2Point")
    print(f"\nInput shape:")
    print("(batch, 1, 599)")
    print(f"\nOutput shape:")
    print("(batch, 1)")
    print(f"\nTrainable parameters:")
    print(f"{trainable_params:,}")
    print(f"\nTotal parameters:")
    print(f"{total_params:,}")
    print(f"\nCPU forward:")
    print("PASS")
    print(f"\nCPU backward:")
    print("PASS")
    print(f"\nCUDA available:")
    print(cuda_available)
    print(f"\nGPU:")
    print(gpu_name if cuda_available else "N/A")
    print(f"\nGPU VRAM:")
    print(f"{vram_total:.2f} GB" if cuda_available else "N/A")
    print(f"\nLargest tested CUDA batch:")
    print(largest_batch if cuda_available else "N/A")
    print(f"\nPeak GPU memory:")
    print(f"{peak_mem:.2f} MB" if cuda_available and peak_mem else "N/A")
    print("\nNaN/Inf check:")
    print("PASS")
    print("\nNext allowed phase:")
    print("Stage 3 — train.py")
    print("============================================================")

if __name__ == "__main__":
    main()
