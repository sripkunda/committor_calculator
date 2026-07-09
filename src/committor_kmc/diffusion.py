from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator

from .data import PairData


@dataclass(frozen=True)
class DiffusionField:
    axes: tuple[np.ndarray, ...]
    tensor: np.ndarray
    density: np.ndarray
    periodic: tuple[bool, ...]
    periods: np.ndarray | None = None

    @property
    def dimension(self):
        return len(self.axes)

    def evaluate(self, points):
        points = np.asarray(points, dtype=float).copy()
        if self.periods is not None:
            for dimension, is_periodic in enumerate(self.periodic):
                if is_periodic:
                    lower = self.axes[dimension][0]
                    period = self.periods[dimension]
                    points[:, dimension] = (
                        points[:, dimension] - lower
                    ) % period + lower
        output = np.empty((points.shape[0], self.dimension, self.dimension))
        for row in range(self.dimension):
            for column in range(self.dimension):
                values = self.tensor[..., row, column]
                if self.periodic[row] or self.periodic[column]:
                    padded_axes, padded_values = _periodic_padding(
                        self.axes, values, self.periodic, self.periods
                    )
                else:
                    padded_axes, padded_values = self.axes, values
                interpolator = RegularGridInterpolator(
                    padded_axes,
                    padded_values,
                    bounds_error=False,
                    fill_value=None,
                )
                output[:, row, column] = interpolator(points)
        return output

    def scaled(self, factor):
        return DiffusionField(
            axes=self.axes,
            tensor=float(factor) * self.tensor,
            density=self.density,
            periodic=self.periodic,
            periods=self.periods,
        )


def project_psd(tensor, floor=1e-10):
    shape = tensor.shape
    flat = tensor.reshape(-1, shape[-1], shape[-1]).copy()
    for index in range(flat.shape[0]):
        symmetric = 0.5 * (flat[index] + flat[index].T)
        values, vectors = np.linalg.eigh(symmetric)
        flat[index] = vectors @ np.diag(np.clip(values, floor, None)) @ vectors.T
    return flat.reshape(shape)


def estimate_binned_diffusion(
    pairs: PairData,
    frame_interval,
    bins,
    domain,
    smooth_sigma=1.0,
    periodic=None,
    periods=None,
    minimum_count_fraction=1e-8,
):
    if frame_interval <= 0:
        raise ValueError("frame_interval must be positive.")
    pairs = pairs.normalized()
    dimension = pairs.start.shape[1]
    domain = np.asarray(domain, dtype=float)
    bins = np.broadcast_to(np.asarray(bins, dtype=int), (dimension,))
    periodic = tuple(False for _ in range(dimension)) if periodic is None else tuple(periodic)
    periods = None if periods is None else np.asarray(periods, dtype=float)
    edges = [
        np.linspace(domain[index, 0], domain[index, 1], bins[index] + 1)
        for index in range(dimension)
    ]
    axes = tuple(0.5 * (edge[:-1] + edge[1:]) for edge in edges)
    increments = pairs.stop - pairs.start
    if periods is not None:
        for index, is_periodic in enumerate(periodic):
            if is_periodic:
                period = periods[index]
                increments[:, index] = (
                    increments[:, index] + 0.5 * period
                ) % period - 0.5 * period

    counts, _ = np.histogramdd(
        pairs.start, bins=edges, weights=pairs.weights
    )
    mode = tuple("wrap" if flag else "nearest" for flag in periodic)
    smoothed_counts = gaussian_filter(counts, smooth_sigma, mode=mode)
    safe_counts = np.maximum(
        smoothed_counts, minimum_count_fraction * smoothed_counts.max()
    )
    tensor = np.zeros(counts.shape + (dimension, dimension))
    for row in range(dimension):
        for column in range(row, dimension):
            moment, _ = np.histogramdd(
                pairs.start,
                bins=edges,
                weights=(
                    pairs.weights
                    * increments[:, row]
                    * increments[:, column]
                    / frame_interval
                ),
            )
            moment = gaussian_filter(moment, smooth_sigma, mode=mode)
            tensor[..., row, column] = moment / safe_counts
            tensor[..., column, row] = tensor[..., row, column]
    tensor = project_psd(tensor)
    density = smoothed_counts / max(smoothed_counts.sum(), 1e-15)
    return DiffusionField(
        axes=axes,
        tensor=tensor,
        density=density,
        periodic=periodic,
        periods=periods,
    )


def _periodic_padding(axes, values, periodic, periods):
    padded_axes = list(axes)
    padded_values = values
    for dimension, is_periodic in enumerate(periodic):
        if not is_periodic:
            continue
        period = periods[dimension]
        axis = padded_axes[dimension]
        padded_axes[dimension] = np.concatenate(
            [[axis[-1] - period], axis, [axis[0] + period]]
        )
        first = np.take(padded_values, [-1], axis=dimension)
        last = np.take(padded_values, [0], axis=dimension)
        padded_values = np.concatenate(
            [first, padded_values, last], axis=dimension
        )
    return tuple(padded_axes), padded_values
