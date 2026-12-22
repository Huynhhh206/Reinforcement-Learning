"""Roi rac hoa state lien tuc cua CartPole thanh tuple chi so bin."""
import numpy as np

BINS = (6, 6, 6, 6)
BOUNDS = [
    (-2.4, 2.4),      # cart position
    (-3.0, 3.0),      # cart velocity (clipped, vi gymnasium bao +-inf)
    (-0.209, 0.209),  # pole angle (nguong ket thuc episode ~12 do)
    (-3.5, 3.5),      # pole angular velocity (clipped)
]


def discretize(state, bins=BINS, bounds=BOUNDS):
    indices = []
    for value, (low, high), n_bins in zip(state, bounds, bins):
        clipped = np.clip(value, low, high)
        edges = np.linspace(low, high, n_bins - 1)
        idx = int(np.digitize(clipped, edges))
        indices.append(min(idx, n_bins - 1))
    return tuple(indices)
