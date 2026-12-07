"""MNIST / Fashion-MNIST as small, full-batch tensors for Hessian experiments."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

# repo root / data  (src/hessian2l/data.py -> parents[2] is the repo root)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}


def _subsample(x, y, n, generator):
    """Randomly pick n samples (without replacement)."""
    idx = torch.randperm(len(x), generator=generator)[:n]
    return x[idx], y[idx]


def _preprocess(x_uint8, pool):
    """(N, 28, 28) uint8  ->  (N, d) float32, d = (28 // pool) ** 2."""
    x = x_uint8.float() / 255.0                  # (N, 28, 28), values in [0, 1]
    x = x.unsqueeze(1)                           # (N, 1, 28, 28): add channel dim
    if pool > 1:
        x = F.avg_pool2d(x, kernel_size=pool)    # (N, 1, 28/pool, 28/pool)
    return x.flatten(start_dim=1)                # (N, d)


def load_mnist(n_train=2000, n_test=1000, pool=4, dataset="mnist",
               root=DATA_DIR, seed=0):
    """
    Returns (x_train, y_train, x_test, y_test)
      x: (n, d) float32, standardized with the training-set mean/std
      y: (n,)   int64 class labels 0-9
    """
    if dataset not in _DATASETS:
        raise ValueError(f"dataset must be one of {list(_DATASETS)}, got {dataset!r}")
    if 28 % pool != 0:
        raise ValueError(f"pool must divide 28 (1, 2, 4, 7, 14), got {pool}")

    cls = _DATASETS[dataset]
    train = cls(root, train=True, download=True)
    test = cls(root, train=False, download=True)

    g = torch.Generator().manual_seed(seed)
    x_tr, y_tr = _subsample(train.data, train.targets, n_train, g)
    x_te, y_te = _subsample(test.data, test.targets, n_test, g)

    x_tr = _preprocess(x_tr, pool)
    x_te = _preprocess(x_te, pool)

    # standardize with TRAINING statistics only (one global mean / std)
    mean, std = x_tr.mean(), x_tr.std()
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    return x_tr, y_tr, x_te, y_te
