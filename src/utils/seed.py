"""src/utils/seed.py — Fixation deterministe des graines aleatoires."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int, include_torch: bool = False) -> None:
    """Fixe les graines aleatoires pour random, NumPy et optionnellement PyTorch."""
    random.seed(seed)
    np.random.seed(seed)

    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
