from __future__ import annotations

import numpy as np


def weighted_rmse(estimate, reference, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sqrt(np.sum(weights * (estimate - reference) ** 2)))


def weighted_correlation(first, second, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    first_centered = first - np.sum(weights * first)
    second_centered = second - np.sum(weights * second)
    covariance = np.sum(weights * first_centered * second_centered)
    variance = np.sqrt(
        np.sum(weights * first_centered**2)
        * np.sum(weights * second_centered**2)
    )
    return float(covariance / variance)


def solution_range(solution, basis, points):
    values = solution.evaluate(basis, points)
    return float(values.min()), float(values.max())
