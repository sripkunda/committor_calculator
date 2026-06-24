from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def wrapped_difference(values: np.ndarray, center: np.ndarray, periods: np.ndarray):
    difference = np.asarray(values, dtype=float) - np.asarray(center, dtype=float)
    return (difference + 0.5 * periods) % periods - 0.5 * periods


class State(Protocol):
    name: str

    def contains(self, points: np.ndarray) -> np.ndarray: ...

    def collocation_points(self, resolution: int = 11) -> np.ndarray: ...


@dataclass(frozen=True)
class BoxState:
    lower: np.ndarray
    upper: np.ndarray
    name: str = "state"

    def __post_init__(self):
        lower = np.asarray(self.lower, dtype=float)
        upper = np.asarray(self.upper, dtype=float)
        if lower.shape != upper.shape or np.any(upper <= lower):
            raise ValueError("Box bounds must have matching shape and upper > lower.")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @classmethod
    def from_center(cls, center, side, name="state"):
        center = np.asarray(center, dtype=float)
        side = np.broadcast_to(np.asarray(side, dtype=float), center.shape)
        return cls(center - 0.5 * side, center + 0.5 * side, name=name)

    def contains(self, points):
        points = np.asarray(points, dtype=float)
        return np.all((points >= self.lower) & (points <= self.upper), axis=1)

    def collocation_points(self, resolution=11):
        axes = [
            np.linspace(low, high, resolution)
            for low, high in zip(self.lower, self.upper)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.column_stack([coordinate.ravel() for coordinate in mesh])


@dataclass(frozen=True)
class EllipseState:
    center: np.ndarray
    radii: np.ndarray
    name: str = "state"
    periods: np.ndarray | None = None

    def __post_init__(self):
        center = np.asarray(self.center, dtype=float)
        radii = np.asarray(self.radii, dtype=float)
        if center.shape != radii.shape or np.any(radii <= 0):
            raise ValueError("Ellipse center and positive radii must match.")
        periods = None
        if self.periods is not None:
            periods = np.broadcast_to(np.asarray(self.periods, dtype=float), center.shape)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radii", radii)
        object.__setattr__(self, "periods", periods)

    def _difference(self, points):
        if self.periods is None:
            return np.asarray(points, dtype=float) - self.center
        return wrapped_difference(points, self.center, self.periods)

    def contains(self, points):
        scaled = self._difference(points) / self.radii
        return np.sum(scaled**2, axis=1) <= 1.0

    def collocation_points(self, resolution=15):
        if self.center.size != 2:
            raise NotImplementedError("Ellipse collocation currently supports 2D.")
        axis = np.linspace(-1.0, 1.0, resolution)
        u, v = np.meshgrid(axis, axis, indexing="ij")
        mask = u**2 + v**2 <= 1.0
        points = self.center + np.column_stack(
            [u[mask] * self.radii[0], v[mask] * self.radii[1]]
        )
        if self.periods is not None:
            points = (points + 0.5 * self.periods) % self.periods - 0.5 * self.periods
        return points
