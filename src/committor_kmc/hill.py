from __future__ import annotations

import numpy as np


def weighted_average(values, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sum(weights * np.asarray(values, dtype=float)))


def evaluate_hill_rate(
    segments,
    source,
    target,
    committor_function,
    frame_interval=1.0,
):
    source_points = []
    source_weights = []
    exit_points = []
    exit_weights = []
    occupancy_time = 0.0
    exit_flux = 0.0
    direct_target_flux = 0.0

    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        trajectory = segments.frames[start:stop]
        if trajectory.shape[0] < 2:
            continue
        frame_weights = segments.frame_multipliers(start, stop - 1)
        interval_weight = segment_weight / (trajectory.shape[0] - 1)
        in_source = source.contains(trajectory)
        source_mask = in_source[:-1]
        if np.any(source_mask):
            weights = interval_weight * frame_weights[source_mask] * frame_interval
            source_points.append(trajectory[:-1][source_mask])
            source_weights.append(weights)
            occupancy_time += weights.sum()

        exits = in_source[:-1] & (~in_source[1:])
        if np.any(exits):
            weights = interval_weight * frame_weights[exits]
            exits_next = trajectory[1:][exits]
            exit_points.append(exits_next)
            exit_weights.append(weights)
            exit_flux += weights.sum()
            direct_target_flux += weights[target.contains(exits_next)].sum()

    if occupancy_time <= 0 or exit_flux <= 0 or not exit_points:
        return {"error": "No source occupancy or source exits were observed."}

    exit_points = np.vstack(exit_points)
    exit_weights = np.concatenate(exit_weights)
    q_exit = np.clip(committor_function(exit_points), 0.0, 1.0)
    mean_q = weighted_average(q_exit, exit_weights)
    exit_rate = float(exit_flux / occupancy_time)
    rate = exit_rate * mean_q
    return {
        "occupancy_time": float(occupancy_time),
        "exit_flux": float(exit_flux),
        "direct_target_flux": float(direct_target_flux),
        "exit_rate": exit_rate,
        "exit_count": int(exit_points.shape[0]),
        "effective_exit_count": float(
            1.0 / np.sum((exit_weights / exit_weights.sum()) ** 2)
        ),
        "mean_q_on_exits": float(mean_q),
        "rate": float(rate),
        "mfpt": float(1.0 / rate) if rate > 0 else float("inf"),
        "q_exit_quantiles": np.quantile(q_exit, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }


def hill_scale_for_pair(
    label,
    segments,
    source,
    target,
    q_function,
    mfpt_function,
    frame_interval=1.0,
):
    source_points = []
    source_weights = []
    exit_points = []
    exit_weights = []
    source_occupancy = 0.0
    exit_flux = 0.0

    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        trajectory = segments.frames[start:stop]
        if trajectory.shape[0] < 2:
            continue
        in_source = source.contains(trajectory)
        frame_weights = segments.frame_multipliers(start, stop - 1)
        interval_weight = segment_weight / (trajectory.shape[0] - 1)
        source_mask = in_source[:-1]
        if np.any(source_mask):
            weights = interval_weight * frame_weights[source_mask] * frame_interval
            source_points.append(trajectory[:-1][source_mask])
            source_weights.append(weights)
            source_occupancy += weights.sum()

        exits = in_source[:-1] & (~in_source[1:])
        if np.any(exits):
            weights = interval_weight * frame_weights[exits]
            exit_points.append(trajectory[1:][exits])
            exit_weights.append(weights)
            exit_flux += weights.sum()

    if not source_points or not exit_points or source_occupancy <= 0:
        return {"label": label, "error": "No source occupancy or exits."}

    source_points = np.vstack(source_points)
    source_weights = np.concatenate(source_weights)
    exit_points = np.vstack(exit_points)
    exit_weights = np.concatenate(exit_weights)
    q_exit = np.clip(q_function(exit_points), 0.0, 1.0)
    exit_rate = exit_flux / source_occupancy
    reactive_exit_probability = weighted_average(q_exit, exit_weights)
    hill_rate = exit_rate * reactive_exit_probability
    hill_mfpt = 1.0 / hill_rate if hill_rate > 0 else float("inf")
    variational_mfpt = weighted_average(mfpt_function(source_points), source_weights)
    return {
        "label": label,
        "source_occupancy_time": float(source_occupancy),
        "exit_flux": float(exit_flux),
        "exit_rate": float(exit_rate),
        "exit_count": int(exit_points.shape[0]),
        "effective_exit_count": float(
            1.0 / np.sum((exit_weights / exit_weights.sum()) ** 2)
        ),
        "mean_q_on_exits": float(reactive_exit_probability),
        "hill_rate": float(hill_rate),
        "hill_mfpt": float(hill_mfpt),
        "variational_mfpt": float(variational_mfpt),
        "scale": float(variational_mfpt / hill_mfpt),
        "q_exit_quantiles": np.quantile(q_exit, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }
