"""
src/training/dataset.py - Memory-safe Dataset for Seq2Point NILM

Windows Multiprocessing Compatible:
- Does NOT open np.load(..., mmap_mode="r") in __init__
- Stores file paths and lightweight metadata only
- Lazily opens _X_mmap and _y_mmap in each worker process
- Strips open memmap handles during pickling/__getstate__
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def _get_npy_length(file_path: str) -> int:
    """Read the length from .npy file header without keeping open memmap handles."""
    with open(file_path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        elif hasattr(np.lib.format, "read_array_header_3_0") and version == (3, 0):
            shape, _, _ = np.lib.format.read_array_header_3_0(f)
        else:
            m = np.load(file_path, mmap_mode="r")
            shape = m.shape
            del m
    return shape[0]


class NILMDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for Seq2Point NILM.
    
    Windows Multiprocessing Compatible:
    - Does NOT open np.load(..., mmap_mode='r') in __init__
    - Stores file paths and lightweight metadata only
    - Lazily initializes _X_mmap and _y_mmap in each worker process upon __getitem__
    - Guarantees memmap handles are never pickled during process spawning
    """
    def __init__(self, X_path, y_path, max_samples=None):
        self.X_path = str(X_path)
        self.y_path = str(y_path)
        self.max_samples = max_samples
        
        self._X_mmap = None
        self._y_mmap = None
        
        total_samples = _get_npy_length(self.X_path)
        if max_samples is not None and max_samples < total_samples:
            self.length = max_samples
        else:
            self.length = total_samples

    def __len__(self):
        return self.length

    def _init_mmaps(self):
        if self._X_mmap is None:
            self._X_mmap = np.load(self.X_path, mmap_mode="r")
        if self._y_mmap is None:
            self._y_mmap = np.load(self.y_path, mmap_mode="r")

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Index {idx} out of bounds for dataset of length {self.length}")
            
        if self._X_mmap is None or self._y_mmap is None:
            self._init_mmaps()
            
        # Read from memory map, add channel dimension: (1, 599) and target (1,)
        x = np.expand_dims(self._X_mmap[idx], axis=0).astype(np.float32)
        y = np.array([self._y_mmap[idx]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_X_mmap"] = None
        state["_y_mmap"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._X_mmap = None
        self._y_mmap = None
