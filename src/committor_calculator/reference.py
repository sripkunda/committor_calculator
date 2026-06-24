from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def build_reversible_grid_generator(
    potential,
    domain,
    shape=(140, 140),
    diffusion=1.0,
    beta=1.0,
):
    domain = np.asarray(domain, dtype=float)
    x = np.linspace(domain[0, 0], domain[0, 1], shape[0])
    y = np.linspace(domain[1, 0], domain[1, 1], shape[1])
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    x_grid, y_grid = np.meshgrid(x, y, indexing="ij")
    energy = potential(x_grid, y_grid)
    size = shape[0] * shape[1]
    rows = []
    columns = []
    values = []
    diagonal = np.zeros(size)

    def flat(i, j):
        return i * shape[1] + j

    def add_edge(i0, j0, i1, j1, spacing):
        first = flat(i0, j0)
        second = flat(i1, j1)
        delta = energy[i1, j1] - energy[i0, j0]
        forward = diffusion / spacing**2 * np.exp(-0.5 * beta * delta)
        backward = diffusion / spacing**2 * np.exp(0.5 * beta * delta)
        rows.extend([first, second])
        columns.extend([second, first])
        values.extend([forward, backward])
        diagonal[first] -= forward
        diagonal[second] -= backward

    for i in range(shape[0] - 1):
        for j in range(shape[1]):
            add_edge(i, j, i + 1, j, dx)
    for i in range(shape[0]):
        for j in range(shape[1] - 1):
            add_edge(i, j, i, j + 1, dy)
    indices = np.arange(size)
    rows.extend(indices)
    columns.extend(indices)
    values.extend(diagonal)
    generator = sp.coo_matrix(
        (values, (rows, columns)), shape=(size, size)
    ).tocsr()
    stationary = np.exp(-beta * (energy.ravel() - energy.min()))
    stationary /= stationary.sum()
    points = np.column_stack([x_grid.ravel(), y_grid.ravel()])
    return generator, points, stationary, x_grid, y_grid


def solve_reference_committor(generator, points, state_a, state_b):
    matrix = generator.tolil(copy=True)
    right_hand_side = np.zeros(points.shape[0])
    mask_a = state_a.contains(points)
    mask_b = state_b.contains(points)
    boundary = np.flatnonzero(mask_a | mask_b)
    matrix[boundary, :] = 0.0
    matrix[boundary, boundary] = 1.0
    right_hand_side[mask_b] = 1.0
    return spsolve(matrix.tocsr(), right_hand_side)


def solve_reference_mfpt(generator, points, target):
    matrix = generator.tolil(copy=True)
    right_hand_side = -np.ones(points.shape[0])
    boundary = np.flatnonzero(target.contains(points))
    matrix[boundary, :] = 0.0
    matrix[boundary, boundary] = 1.0
    right_hand_side[boundary] = 0.0
    return spsolve(matrix.tocsr(), right_hand_side)


def weighted_state_average(values, points, stationary, state):
    mask = state.contains(points)
    weights = stationary[mask]
    return float(np.sum(weights * values[mask]) / weights.sum())
