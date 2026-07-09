from __future__ import annotations

import ast
import re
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
    frame_weights: np.ndarray | None = None

    @property
    def n_segments(self):
        return self.weights.size

    def frame_multipliers(self, start, stop):
        if self.frame_weights is None:
            return np.ones(stop - start, dtype=float)
        return self.frame_weights[start:stop]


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
            cached["frame_weights"] if "frame_weights" in cached else None,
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


def load_lineage_dat_segments(paths, cache_path=None, periods=None, beta=1.0):
    cache_path = None if cache_path is None else Path(cache_path)
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        return SegmentData(
            cached["frames"],
            cached["offsets"],
            cached["weights"],
            cached["iterations"],
            cached["lineages"],
            cached["frame_weights"] if "frame_weights" in cached else None,
        )

    all_frames = []
    all_frame_weights = []
    offsets = [0]
    weights = []
    iterations = []
    lineages = []
    paths = [Path(path) for path in paths]
    root_weight = 1.0 / max(len(paths), 1)
    for lineage_id, path in enumerate(paths):
        blocks = _read_lineage_dat_blocks(path, periods, beta=beta)
        child_counts = {}
        for block in blocks:
            parent = block["parent"]
            if parent is not None:
                child_counts[parent] = child_counts.get(parent, 0) + 1
        block_weights = {}
        for block in sorted(blocks, key=lambda item: item["iteration"]):
            key = block["key"]
            parent = block["parent"]
            if block["weight"] is not None:
                weight = block["weight"]
            elif parent is None:
                weight = root_weight
            else:
                parent_weight = block_weights.get(parent, 0.0)
                weight = parent_weight / child_counts[parent]
            block_weights[key] = weight
            all_frames.append(block["trajectory"])
            if block["frame_weights"] is not None:
                all_frame_weights.append(block["frame_weights"])
            offsets.append(offsets[-1] + block["trajectory"].shape[0])
            weights.append(weight)
            iterations.append(block["iteration"])
            lineages.append(lineage_id)

    frame_weights = None
    if all_frame_weights:
        if len(all_frame_weights) != len(all_frames):
            raise ValueError("Only some lineage blocks contained dV bias weights.")
        frame_weights = np.concatenate(all_frame_weights)

    result = SegmentData(
        frames=np.concatenate(all_frames),
        offsets=np.asarray(offsets, dtype=np.int64),
        weights=np.asarray(weights, dtype=float),
        iterations=np.asarray(iterations, dtype=np.int64),
        lineages=np.asarray(lineages, dtype=np.int64),
        frame_weights=frame_weights,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "frames": result.frames,
            "offsets": result.offsets,
            "weights": result.weights,
            "iterations": result.iterations,
            "lineages": result.lineages,
        }
        if result.frame_weights is not None:
            arrays["frame_weights"] = result.frame_weights
        np.savez_compressed(cache_path, **arrays)
    return result


def _read_lineage_dat_blocks(path, periods=None, beta=1.0):
    blocks = []
    current = None
    columns = None
    header = re.compile(
        r"walker_id=(?P<walker>[^ ]+) iteration=(?P<iteration>[^, ;]+)"
        r"(?:, weight=(?P<weight>[^ ]+))? ; "
        r"parent_id=(?P<parent>[^,]+), iteration=(?P<parent_iteration>.+)$"
    )
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# Columns:"):
                columns = line.split(":", 1)[1].strip().split()
                continue
            if line.startswith("# walker_id"):
                if current is not None:
                    _finish_dat_block(blocks, current, periods, beta=beta)
                match = header.search(line.strip())
                if match is None:
                    raise ValueError(f"Could not parse lineage header: {line!r}")
                walker = int(match.group("walker"))
                iteration = int(match.group("iteration"))
                parent_text = match.group("parent")
                parent_iteration_text = match.group("parent_iteration")
                parent = None
                if parent_text != "None" and parent_iteration_text != "None":
                    parent = (int(parent_iteration_text), int(parent_text))
                weight = (
                    None
                    if match.group("weight") is None
                    else float(match.group("weight"))
                )
                current = {
                    "key": (iteration, walker),
                    "parent": parent,
                    "weight": weight,
                    "iteration": iteration,
                    "rows": [],
                }
            elif line.strip() and not line.startswith("#"):
                if current is None:
                    continue
                values = [float(value) for value in line.split()]
                if columns is not None and columns[:3] == ["x", "y", "dV"]:
                    current["rows"].append(values[:3])
                else:
                    current["rows"].append(values[:2])
    if current is not None:
        _finish_dat_block(blocks, current, periods, beta=beta)
    return blocks


def _finish_dat_block(blocks, current, periods, beta=1.0):
    rows = np.asarray(current["rows"], dtype=float)
    trajectory = rows[:, :2]
    frame_weights = None
    if rows.shape[1] >= 3:
        frame_weights = np.exp(float(beta) * rows[:, 2])
    if periods is not None:
        trajectory = wrap_periodic(trajectory, periods)
    blocks.append(
        {
            "key": current["key"],
            "parent": current["parent"],
            "weight": current["weight"],
            "iteration": current["iteration"],
            "trajectory": trajectory,
            "frame_weights": frame_weights,
        }
    )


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
        frame_weights = segments.frame_multipliers(start, stop - lag_steps)
        weight_blocks.append(segment_weight * frame_weights / count)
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
