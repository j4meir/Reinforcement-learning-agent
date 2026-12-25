"""Shared helpers: reproducibility, file I/O, and simple statistics."""
import json
import os
import random

import numpy as np
import torch


def set_global_seed(seed):
    """Seed Python, NumPy and PyTorch so runs can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dirs(*paths):
    """Create each directory (and parents) if it does not already exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)


def save_json(obj, path):
    """Write an object to a JSON file with readable indentation."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def load_json(path):
    """Read a JSON file and return the parsed object."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def moving_average(values, window):
    """Trailing moving average. The first window-1 points average what is available."""
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out[i] = values[lo : i + 1].mean()
    return out
