"""
tests/test_dataset_dataloader.py - Regression test for Windows multi-worker DataLoader with NILMDataset
"""

import pickle
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.training.dataset import NILMDataset


@pytest.fixture
def synthetic_npy_dataset(tmp_path):
    """Creates synthetic .npy files for X and y to test NILMDataset."""
    n_samples = 200
    window_length = 599
    
    np.random.seed(42)
    X_data = np.random.randn(n_samples, window_length).astype(np.float32)
    y_data = np.random.randn(n_samples).astype(np.float32)
    
    x_path = tmp_path / "synthetic_train_X.npy"
    y_path = tmp_path / "synthetic_train_y.npy"
    
    np.save(str(x_path), X_data)
    np.save(str(y_path), y_data)
    
    return str(x_path), str(y_path), X_data, y_data


def test_nilm_dataset_lazy_initialization(synthetic_npy_dataset):
    x_path, y_path, X_data, y_data = synthetic_npy_dataset
    dataset = NILMDataset(x_path, y_path)
    
    # 1. Verification: mmaps must NOT be opened in __init__
    assert dataset._X_mmap is None
    assert dataset._y_mmap is None
    assert len(dataset) == len(X_data)
    
    # 2. Verification: first access lazily opens mmaps
    x_sample, y_sample = dataset[0]
    assert dataset._X_mmap is not None
    assert dataset._y_mmap is not None
    assert x_sample.shape == (1, 599)
    assert y_sample.shape == (1,)
    assert np.allclose(x_sample.squeeze(0).numpy(), X_data[0])
    assert np.isclose(y_sample.squeeze(0).numpy(), y_data[0])


def test_nilm_dataset_pickling_safety(synthetic_npy_dataset):
    x_path, y_path, _, _ = synthetic_npy_dataset
    dataset = NILMDataset(x_path, y_path)
    
    # Trigger lazy load
    _ = dataset[0]
    assert dataset._X_mmap is not None
    
    # Pickle and unpickle
    pickled = pickle.dumps(dataset)
    unpickled = pickle.loads(pickled)
    
    # After unpickling, mmaps must be None until accessed
    assert unpickled._X_mmap is None
    assert unpickled._y_mmap is None
    
    x_sample, y_sample = unpickled[5]
    assert unpickled._X_mmap is not None
    assert x_sample.shape == (1, 599)
    assert y_sample.shape == (1,)


def test_dataloader_workers_equivalence(synthetic_npy_dataset):
    x_path, y_path, _, _ = synthetic_npy_dataset
    
    batch_size = 32
    ds_w0 = NILMDataset(x_path, y_path)
    ds_w4 = NILMDataset(x_path, y_path)
    
    loader_w0 = DataLoader(ds_w0, batch_size=batch_size, shuffle=False, num_workers=0)
    loader_w4 = DataLoader(ds_w4, batch_size=batch_size, shuffle=False, num_workers=4)
    
    batches_w0 = list(loader_w0)
    batches_w4 = list(loader_w4)
    
    assert len(batches_w0) == len(batches_w4)
    assert len(batches_w0) > 0
    
    for (x0, y0), (x4, y4) in zip(batches_w0, batches_w4):
        # 1. Shapes identical
        assert x0.shape == x4.shape
        assert y0.shape == y4.shape
        assert x0.shape[1:] == (1, 599)
        assert y0.shape[1:] == (1,)
        
        # 2. Values identical
        assert torch.equal(x0, x4)
        assert torch.equal(y0, y4)
        
        # 3. No NaN / Inf
        assert not torch.isnan(x0).any() and not torch.isinf(x0).any()
        assert not torch.isnan(y0).any() and not torch.isinf(y0).any()
        assert not torch.isnan(x4).any() and not torch.isinf(x4).any()
        assert not torch.isnan(y4).any() and not torch.isinf(y4).any()


def test_dataset_max_samples(synthetic_npy_dataset):
    x_path, y_path, _, _ = synthetic_npy_dataset
    max_samples = 50
    dataset = NILMDataset(x_path, y_path, max_samples=max_samples)
    assert len(dataset) == max_samples
    
    loader = DataLoader(dataset, batch_size=10, shuffle=False, num_workers=4)
    total_samples = sum(x.size(0) for x, _ in loader)
    assert total_samples == max_samples
