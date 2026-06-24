from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import PairData


@dataclass(frozen=True)
class DirichletModel:
    stiffness: np.ndarray
    mean_basis: np.ndarray
    diffusion_scale: float
    quadrature_size: int

    @property
    def size(self):
        return self.stiffness.shape[0]

    def scaled(self, factor):
        return DirichletModel(
            stiffness=float(factor) * self.stiffness,
            mean_basis=self.mean_basis,
            diffusion_scale=float(factor) * self.diffusion_scale,
            quadrature_size=self.quadrature_size,
        )


@dataclass(frozen=True)
class VariationalSolution:
    coefficients: np.ndarray
    boundary_rmse: float
    ridge: float
    boundary_penalty: float
    problem: str

    def evaluate(self, basis, points):
        return basis.evaluate(points) @ self.coefficients


def build_dirichlet_model(
    quadrature_points,
    quadrature_weights,
    basis,
    diffusion_field,
):
    points = np.asarray(quadrature_points, dtype=float)
    weights = np.asarray(quadrature_weights, dtype=float)
    weights = weights / weights.sum()
    values, gradients = basis.evaluate_with_gradient(points)
    diffusion = diffusion_field.evaluate(points)
    stiffness = 0.5 * np.einsum(
        "n,nki,nij,nlj->kl",
        weights,
        gradients,
        diffusion,
        gradients,
        optimize=True,
    )
    stiffness = 0.5 * (stiffness + stiffness.T)
    mean_basis = np.einsum("n,nk->k", weights, values, optimize=True)
    return DirichletModel(
        stiffness=stiffness,
        mean_basis=mean_basis,
        diffusion_scale=1.0,
        quadrature_size=points.shape[0],
    )


def empirical_quadrature(pairs: PairData, size=None, seed=0):
    sample = pairs.weighted_resample(size, seed=seed).normalized()
    return sample.start, sample.weights


def _boundary_system(basis, states, targets, resolution):
    points = []
    values = []
    for state, target in zip(states, targets):
        state_points = state.collocation_points(resolution)
        points.append(state_points)
        values.append(np.full(state_points.shape[0], target, dtype=float))
    points = np.vstack(points)
    return basis.evaluate(points), np.concatenate(values)


def _solve(
    model,
    basis,
    states,
    targets,
    source,
    problem,
    ridge,
    boundary_penalty,
    boundary_resolution,
    regularization_matrix,
):
    boundary_matrix, boundary_values = _boundary_system(
        basis, states, targets, boundary_resolution
    )
    scale = max(np.trace(model.stiffness) / model.size, 1e-15)
    penalty = boundary_penalty * scale
    if regularization_matrix is None:
        regularization_matrix = np.eye(model.size)
    hessian = (
        model.stiffness
        + penalty
        * boundary_matrix.T
        @ boundary_matrix
        / boundary_matrix.shape[0]
        + ridge * scale * regularization_matrix
    )
    right_hand_side = (
        source
        + penalty
        * boundary_matrix.T
        @ boundary_values
        / boundary_matrix.shape[0]
    )
    coefficients = np.linalg.solve(
        hessian + 1e-14 * np.eye(model.size), right_hand_side
    )
    boundary_error = boundary_matrix @ coefficients - boundary_values
    return VariationalSolution(
        coefficients=coefficients,
        boundary_rmse=float(np.sqrt(np.mean(boundary_error**2))),
        ridge=ridge,
        boundary_penalty=boundary_penalty,
        problem=problem,
    )


def solve_committor(
    model,
    basis,
    state_a,
    state_b,
    ridge=1e-4,
    boundary_penalty=1e6,
    boundary_resolution=15,
    regularization_matrix=None,
):
    return _solve(
        model,
        basis,
        [state_a, state_b],
        [0.0, 1.0],
        np.zeros(model.size),
        "committor",
        ridge,
        boundary_penalty,
        boundary_resolution,
        regularization_matrix,
    )


def solve_mfpt(
    model,
    basis,
    target,
    quadrature_points,
    quadrature_weights,
    ridge=1e-4,
    boundary_penalty=1e6,
    boundary_resolution=15,
    regularization_matrix=None,
):
    points = np.asarray(quadrature_points, dtype=float)
    weights = np.asarray(quadrature_weights, dtype=float)
    weights = weights / weights.sum()
    outside = (~target.contains(points)).astype(float)
    source = np.einsum(
        "n,n,nk->k",
        weights,
        outside,
        basis.evaluate(points),
        optimize=True,
    )
    return _solve(
        model,
        basis,
        [target],
        [0.0],
        source,
        "mfpt",
        ridge,
        boundary_penalty,
        boundary_resolution,
        regularization_matrix,
    )
