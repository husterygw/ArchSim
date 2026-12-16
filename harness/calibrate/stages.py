"""Nonnegative stage calibration for the V4 and V4.1 worker paths."""

from itertools import combinations

import numpy as np

from arch_sim.core.codec import digest

from .attention import ROOT, read


def evidence(name):
    doc = read(ROOT / (name + ".json.gz"))
    if digest({k: v for k, v in doc.items() if k != "id"}) != doc["id"]:
        raise ValueError(f"Corrupt attention probe {name}")
    return doc


def nonnegative_fit(x, y):
    """Small exact active-set search with relative residual weighting."""
    scale = y[:, None]
    design = x / scale
    target = np.ones(len(y))
    best_error, best = float("inf"), None
    for size in range(1, design.shape[1] + 1):
        for columns in combinations(range(design.shape[1]), size):
            part = design[:, columns]
            solution = np.linalg.lstsq(part, target, rcond=None)[0]
            if np.any(solution < 0):
                continue
            error = np.mean((part @ solution - target) ** 2)
            if error < best_error:
                best_error = error
                best = np.zeros(design.shape[1])
                best[list(columns)] = solution
    if best is None:
        raise ValueError("no positive Top-K service fit")
    return best.tolist()
