from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

from .data import wrap_periodic


@dataclass(frozen=True)
class ColoredFluxResult:
    mfpt_a_to_b: float
    mfpt_b_to_a: float
    rate_a_to_b: float
    rate_b_to_a: float
    flux_a_to_b: float
    flux_b_to_a: float
    occupancy_a_color: float
    occupancy_b_color: float
    events_a_to_b: int
    events_b_to_a: int
    effective_events_a_to_b: float
    effective_events_b_to_a: float


@dataclass(frozen=True)
class ColoredFluxDataset:
    result: ColoredFluxResult
    points: np.ndarray
    weights: np.ndarray
    colors: np.ndarray


def colored_flux_mfpt_from_gexf(
    path,
    state_a,
    state_b,
    frame_interval=1.0,
    periods=None,
):
    return colored_flux_dataset_from_gexf(
        path,
        state_a,
        state_b,
        frame_interval=frame_interval,
        periods=periods,
        store_points=False,
    ).result


def colored_flux_dataset_from_gexf(
    path,
    state_a,
    state_b,
    frame_interval=1.0,
    periods=None,
    store_points=True,
):
    graph = nx.read_gexf(Path(path))
    predecessors = {}
    for parent, child in graph.edges():
        predecessors.setdefault(child, parent)

    nodes = sorted(
        graph.nodes(data=True),
        key=lambda item: (
            int(item[1].get("iteration", 0)),
            int(item[1].get("walker_id", 0)),
            str(item[0]),
        ),
    )
    final_color = {}
    occupancy = {"A": 0.0, "B": 0.0}
    flux = {"A_to_B": 0.0, "B_to_A": 0.0}
    event_weights = {"A_to_B": [], "B_to_A": []}
    point_blocks = []
    weight_blocks = []
    color_blocks = []

    for node_id, attributes in nodes:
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
        weight = float(attributes.get("weight", 1.0))
        interval_weight = weight / (trajectory.shape[0] - 1)

        parent_color = final_color.get(predecessors.get(node_id))
        color = _initial_color(trajectory[0:1], state_a, state_b, parent_color)
        for index in range(trajectory.shape[0] - 1):
            start = trajectory[index : index + 1]
            stop = trajectory[index + 1 : index + 2]
            color = _initial_color(start, state_a, state_b, color)
            if color == "A":
                occupancy["A"] += interval_weight * frame_interval
                if store_points:
                    point_blocks.append(start.copy())
                    weight_blocks.append([interval_weight * frame_interval])
                    color_blocks.append(["A"])
            elif color == "B":
                occupancy["B"] += interval_weight * frame_interval
                if store_points:
                    point_blocks.append(start.copy())
                    weight_blocks.append([interval_weight * frame_interval])
                    color_blocks.append(["B"])

            enters_a = bool(state_a.contains(stop)[0])
            enters_b = bool(state_b.contains(stop)[0])
            if color == "A" and enters_b:
                increment = interval_weight
                flux["A_to_B"] += increment
                event_weights["A_to_B"].append(increment)
                color = "B"
            elif color == "B" and enters_a:
                increment = interval_weight
                flux["B_to_A"] += increment
                event_weights["B_to_A"].append(increment)
                color = "A"
            elif enters_a:
                color = "A"
            elif enters_b:
                color = "B"
        final_color[node_id] = color

    result = ColoredFluxResult(
        mfpt_a_to_b=_safe_ratio(occupancy["A"], flux["A_to_B"]),
        mfpt_b_to_a=_safe_ratio(occupancy["B"], flux["B_to_A"]),
        rate_a_to_b=_safe_ratio(flux["A_to_B"], occupancy["A"]),
        rate_b_to_a=_safe_ratio(flux["B_to_A"], occupancy["B"]),
        flux_a_to_b=flux["A_to_B"],
        flux_b_to_a=flux["B_to_A"],
        occupancy_a_color=occupancy["A"],
        occupancy_b_color=occupancy["B"],
        events_a_to_b=len(event_weights["A_to_B"]),
        events_b_to_a=len(event_weights["B_to_A"]),
        effective_events_a_to_b=_effective_count(event_weights["A_to_B"]),
        effective_events_b_to_a=_effective_count(event_weights["B_to_A"]),
    )
    if store_points and point_blocks:
        points = np.vstack(point_blocks)
        weights = np.concatenate([np.asarray(block) for block in weight_blocks])
        colors = np.concatenate([np.asarray(block) for block in color_blocks])
    else:
        points = np.empty((0, 2), dtype=float)
        weights = np.empty(0, dtype=float)
        colors = np.empty(0, dtype="<U1")
    return ColoredFluxDataset(result, points, weights, colors)


def _initial_color(point, state_a, state_b, fallback):
    if bool(state_a.contains(point)[0]):
        return "A"
    if bool(state_b.contains(point)[0]):
        return "B"
    return fallback


def _safe_ratio(numerator, denominator):
    if denominator <= 0:
        return float("inf")
    return float(numerator / denominator)


def _effective_count(weights):
    if not weights:
        return 0.0
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(1.0 / np.sum(weights**2))
