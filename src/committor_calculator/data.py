from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class SegmentData:
    frames: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    iterations: np.ndarray
    lineages: np.ndarray

    @property
    def n_segments(self):
        return self.weights.size


@dataclass(frozen=True)
class PairData:
    start: np.ndarray
    stop: np.ndarray
    weights: np.ndarray
    lag_steps: int = 1

    def normalized(self):
        weights = np.asarray(self.weights, dtype=float)
        return PairData(
            self.start,
            self.stop,
            weights / weights.sum(),
            lag_steps=self.lag_steps,
        )

    def subset(self, mask):
        return PairData(
            self.start[mask],
            self.stop[mask],
            self.weights[mask],
            lag_steps=self.lag_steps,
        ).normalized()

    def weighted_resample(self, size, seed=0):
        if size is None or self.start.shape[0] <= size:
            return self.normalized()
        rng = np.random.default_rng(seed)
        probabilities = self.weights / self.weights.sum()
        indices = rng.choice(self.start.shape[0], size=size, replace=True, p=probabilities)
        return PairData(
            self.start[indices],
            self.stop[indices],
            np.full(size, 1.0 / size),
            lag_steps=self.lag_steps,
        )

    def augment_reflection(self, coordinate=0, center=0.0):
        reflected_start = self.start.copy()
        reflected_stop = self.stop.copy()
        reflected_start[:, coordinate] = (
            2.0 * center - reflected_start[:, coordinate]
        )
        reflected_stop[:, coordinate] = 2.0 * center - reflected_stop[:, coordinate]
        return PairData(
            np.vstack([self.start, reflected_start]),
            np.vstack([self.stop, reflected_stop]),
            np.concatenate([0.5 * self.weights, 0.5 * self.weights]),
            lag_steps=self.lag_steps,
        ).normalized()


def wrap_periodic(values, periods):
    periods = np.asarray(periods, dtype=float)
    return (np.asarray(values, dtype=float) + 0.5 * periods) % periods - 0.5 * periods


def load_gexf_segments(path, cache_path=None, periods=None):
    path = Path(path)
    cache_path = None if cache_path is None else Path(cache_path)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        return SegmentData(
            cached["frames"],
            cached["offsets"],
            cached["weights"],
            cached["iterations"],
            cached["lineages"],
        )

    graph = nx.read_gexf(path)
    frame_blocks = []
    offsets = [0]
    weights = []
    iterations = []
    lineages = []
    for _, attributes in graph.nodes(data=True):
        try:
            trajectory = np.asarray(
                ast.literal_eval(attributes.get("data_str", "[]")), dtype=float
            )
        except (SyntaxError, ValueError):
            continue
        if trajectory.ndim != 2 or trajectory.shape[0] < 2:
            continue
        trajectory = trajectory[:, :2]
        if periods is not None:
            trajectory = wrap_periodic(trajectory, periods)
        frame_blocks.append(trajectory)
        offsets.append(offsets[-1] + trajectory.shape[0])
        weights.append(float(attributes.get("weight", 1.0)))
        iterations.append(int(attributes.get("iteration", -1)))
        lineages.append(int(attributes.get("lineage_id", -1)))

    result = SegmentData(
        frames=np.concatenate(frame_blocks),
        offsets=np.asarray(offsets, dtype=np.int64),
        weights=np.asarray(weights, dtype=float),
        iterations=np.asarray(iterations, dtype=np.int64),
        lineages=np.asarray(lineages, dtype=np.int64),
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            frames=result.frames,
            offsets=result.offsets,
            weights=result.weights,
            iterations=result.iterations,
            lineages=result.lineages,
        )
    return result


def transition_pairs(segments, lag_steps=1, domain=None):
    start_blocks = []
    stop_blocks = []
    weight_blocks = []
    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        count = stop - start - lag_steps
        if count <= 0:
            continue
        start_blocks.append(segments.frames[start : stop - lag_steps])
        stop_blocks.append(segments.frames[start + lag_steps : stop])
        weight_blocks.append(np.full(count, segment_weight / count))
    pairs = PairData(
        np.concatenate(start_blocks),
        np.concatenate(stop_blocks),
        np.concatenate(weight_blocks),
        lag_steps=lag_steps,
    ).normalized()
    if domain is not None:
        domain = np.asarray(domain, dtype=float)
        mask = np.all(
            (pairs.start >= domain[:, 0]) & (pairs.start <= domain[:, 1]), axis=1
        )
        mask &= np.all(
            (pairs.stop >= domain[:, 0]) & (pairs.stop <= domain[:, 1]), axis=1
        )
        pairs = pairs.subset(mask)
    return pairs
