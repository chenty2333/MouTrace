"""Ordered centre tracks for one bout. 1 chase, 2 follow, 0 too short."""
import numpy as np


def classify(x, y, fps=30):
    if len(x) < 2:
        return 0
    n = max(1, round(fps / 15))
    k = min(n, len(x) - 1)
    gap = np.linalg.norm(y[:-k] - x[:-k], axis=1)
    left = np.linalg.norm(y[:-k] - x[k:], axis=1)
    gain = 1 - left / np.maximum(gap, 1e-6)
    return 1 if gain.max() * n / k >= .22 else 2
