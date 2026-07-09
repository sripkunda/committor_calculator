from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CosineTensorBasis:
    domain: np.ndarray
    orders: tuple[int, ...]

    def __post_init__(self):
        domain = np.asarray(self.domain, dtype=float)
        if domain.shape != (len(self.orders), 2):
            raise ValueError("Domain must have shape (dimension, 2).")
        object.__setattr__(self, "domain", domain)

    @property
    def size(self):
        return int(np.prod([order + 1 for order in self.orders]))

    def evaluate(self, points):
        points = np.asarray(points, dtype=float)
        factors = []
        for dimension, order in enumerate(self.orders):
            lower, upper = self.domain[dimension]
            coordinate = (points[:, dimension] - lower) / (upper - lower)
            modes = np.arange(order + 1)
            factors.append(np.cos(np.pi * coordinate[:, None] * modes[None, :]))
        values = factors[0]
        for factor in factors[1:]:
            values = np.einsum("ni,nj->nij", values, factor).reshape(
                points.shape[0], -1
            )
        return values

    def evaluate_with_gradient(self, points):
        points = np.asarray(points, dtype=float)
        one_dimensional = []
        derivatives = []
        for dimension, order in enumerate(self.orders):
            lower, upper = self.domain[dimension]
            length = upper - lower
            coordinate = (points[:, dimension] - lower) / length
            modes = np.arange(order + 1)
            angle = np.pi * coordinate[:, None] * modes[None, :]
            one_dimensional.append(np.cos(angle))
            derivatives.append(
                -(np.pi * modes / length)[None, :] * np.sin(angle)
            )
        values = self.evaluate(points)
        gradient = np.empty((points.shape[0], self.size, len(self.orders)))
        for derivative_dimension in range(len(self.orders)):
            factors = [
                derivatives[index]
                if index == derivative_dimension
                else one_dimensional[index]
                for index in range(len(self.orders))
            ]
            product = factors[0]
            for factor in factors[1:]:
                product = np.einsum("ni,nj->nij", product, factor).reshape(
                    points.shape[0], -1
                )
            gradient[:, :, derivative_dimension] = product
        return values, gradient

    def roughness_penalty(self, power=2):
        frequencies = []
        for dimension, order in enumerate(self.orders):
            length = self.domain[dimension, 1] - self.domain[dimension, 0]
            frequencies.append((np.pi * np.arange(order + 1) / length) ** 2)
        mesh = np.meshgrid(*frequencies, indexing="ij")
        squared_frequencies = sum(mesh).ravel()
        return np.diag(squared_frequencies**power)


@dataclass(frozen=True)
class PeriodicFourierBasis:
    periods: np.ndarray
    orders: tuple[int, ...]
    origins: np.ndarray | None = None

    def __post_init__(self):
        periods = np.asarray(self.periods, dtype=float)
        if periods.shape != (len(self.orders),):
            raise ValueError("Periods must match the number of dimensions.")
        origins = (
            -0.5 * periods
            if self.origins is None
            else np.asarray(self.origins, dtype=float)
        )
        object.__setattr__(self, "periods", periods)
        object.__setattr__(self, "origins", origins)

    @property
    def size(self):
        return int(np.prod([1 + 2 * order for order in self.orders]))

    def evaluate(self, points):
        points = np.asarray(points, dtype=float)
        factors = []
        for dimension, order in enumerate(self.orders):
            angle = (
                2.0
                * np.pi
                * (points[:, dimension] - self.origins[dimension])
                / self.periods[dimension]
            )
            columns = [np.ones(points.shape[0])]
            for mode in range(1, order + 1):
                columns.extend([np.cos(mode * angle), np.sin(mode * angle)])
            factors.append(np.column_stack(columns))
        values = factors[0]
        for factor in factors[1:]:
            values = np.einsum("ni,nj->nij", values, factor).reshape(
                points.shape[0], -1
            )
        return values

    def evaluate_with_gradient(self, points):
        points = np.asarray(points, dtype=float)
        one_dimensional = []
        derivatives = []
        for dimension, order in enumerate(self.orders):
            frequency = 2.0 * np.pi / self.periods[dimension]
            angle = frequency * (
                points[:, dimension] - self.origins[dimension]
            )
            columns = [np.ones(points.shape[0])]
            derivative_columns = [np.zeros(points.shape[0])]
            for mode in range(1, order + 1):
                columns.extend(
                    [np.cos(mode * angle), np.sin(mode * angle)]
                )
                derivative_columns.extend(
                    [
                        -mode * frequency * np.sin(mode * angle),
                        mode * frequency * np.cos(mode * angle),
                    ]
                )
            one_dimensional.append(np.column_stack(columns))
            derivatives.append(np.column_stack(derivative_columns))
        values = self.evaluate(points)
        gradient = np.empty((points.shape[0], self.size, len(self.orders)))
        for derivative_dimension in range(len(self.orders)):
            factors = [
                derivatives[index]
                if index == derivative_dimension
                else one_dimensional[index]
                for index in range(len(self.orders))
            ]
            product = factors[0]
            for factor in factors[1:]:
                product = np.einsum("ni,nj->nij", product, factor).reshape(
                    points.shape[0], -1
                )
            gradient[:, :, derivative_dimension] = product
        return values, gradient


@dataclass(frozen=True)
class TensorHatBasis:
    domain: np.ndarray
    shape: tuple[int, ...]
    periodic: tuple[bool, ...] | None = None

    def __post_init__(self):
        domain = np.asarray(self.domain, dtype=float)
        if domain.shape != (len(self.shape), 2):
            raise ValueError("Domain must have shape (dimension, 2).")
        if any(count < 2 for count in self.shape):
            raise ValueError("Each FEM basis dimension needs at least two nodes.")
        periodic = (
            tuple(False for _ in self.shape)
            if self.periodic is None
            else tuple(bool(value) for value in self.periodic)
        )
        if len(periodic) != len(self.shape):
            raise ValueError("periodic must match the number of dimensions.")
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "periodic", periodic)

    @property
    def size(self):
        return int(np.prod(self.shape))

    def evaluate(self, points):
        values, _ = self.evaluate_with_gradient(points)
        return values

    def evaluate_with_gradient(self, points):
        points = np.asarray(points, dtype=float)
        n_points = points.shape[0]
        dimension = len(self.shape)
        values = np.zeros((n_points, self.size), dtype=float)
        gradients = np.zeros((n_points, self.size, dimension), dtype=float)
        one_dimensional = [
            self._one_dimensional_weights(points[:, axis], axis)
            for axis in range(dimension)
        ]
        strides = np.cumprod((1,) + self.shape[::-1])[-2::-1]
        for corner in range(1 << dimension):
            indices = []
            weights = np.ones(n_points, dtype=float)
            derivatives = []
            for axis in range(dimension):
                side = (corner >> axis) & 1
                node_indices, basis_values, basis_derivatives = one_dimensional[axis][side]
                indices.append(node_indices)
                weights *= basis_values
                derivatives.append(basis_derivatives)
            flat = np.zeros(n_points, dtype=np.int64)
            for axis, node_indices in enumerate(indices):
                flat += node_indices * strides[axis]
            np.add.at(values, (np.arange(n_points), flat), weights)
            for derivative_axis in range(dimension):
                derivative_values = derivatives[derivative_axis].copy()
                for axis in range(dimension):
                    if axis == derivative_axis:
                        continue
                    side = (corner >> axis) & 1
                    derivative_values *= one_dimensional[axis][side][1]
                np.add.at(
                    gradients,
                    (np.arange(n_points), flat, np.full(n_points, derivative_axis)),
                    derivative_values,
                )
        return values, gradients

    def _one_dimensional_weights(self, coordinate, axis):
        lower, upper = self.domain[axis]
        count = self.shape[axis]
        length = upper - lower
        if self.periodic[axis]:
            spacing = length / count
            scaled = ((coordinate - lower) % length) / spacing
            left = np.floor(scaled).astype(int) % count
            fraction = scaled - np.floor(scaled)
            right = (left + 1) % count
        else:
            spacing = length / (count - 1)
            scaled = np.clip((coordinate - lower) / spacing, 0.0, count - 1.0)
            left = np.floor(scaled).astype(int)
            left = np.minimum(left, count - 2)
            fraction = scaled - left
            right = left + 1
        left_value = 1.0 - fraction
        right_value = fraction
        left_derivative = np.full_like(left_value, -1.0 / spacing, dtype=float)
        right_derivative = np.full_like(right_value, 1.0 / spacing, dtype=float)
        return (
            (left, left_value, left_derivative),
            (right, right_value, right_derivative),
        )
