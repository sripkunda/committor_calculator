from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MfptCalibration:
    raw_variational_mfpt: float
    empirical_mfpt: float
    diffusion_scale: float
    empirical_hits: int
    empirical_effective_hits: float


@dataclass(frozen=True)
class FirstPassageSamples:
    entry_points: np.ndarray
    weights: np.ndarray
    durations: np.ndarray
    observed: np.ndarray

    @property
    def observed_fraction(self):
        weights = self.weights / self.weights.sum()
        return float(np.sum(weights * self.observed))

    @property
    def effective_sample_size(self):
        weights = self.weights / self.weights.sum()
        return float(1.0 / np.sum(weights**2))


@dataclass(frozen=True)
class KaplanMeierEstimate:
    restricted_mean: float
    max_time: float
    tail_survival: float
    observed_fraction: float
    effective_sample_size: float


def empirical_segment_mfpt(
    segments,
    source,
    target,
    frame_interval,
    require_source_entry=True,
):
    durations = []
    weights = []
    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        trajectory = segments.frames[start:stop]
        in_source = source.contains(trajectory)
        in_target = target.contains(trajectory)
        if require_source_entry:
            source_indices = np.flatnonzero(
                in_source & np.concatenate([[True], ~in_source[:-1]])
            )
        else:
            source_indices = np.flatnonzero(in_source)
        for source_index in source_indices:
            hits = np.flatnonzero(in_target[source_index + 1 :])
            if hits.size == 0:
                continue
            duration = (hits[0] + 1) * frame_interval
            durations.append(duration)
            weights.append(segment_weight)
    if not durations:
        raise ValueError("No complete source-to-target passages were observed.")
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    effective_hits = 1.0 / np.sum(weights**2)
    return (
        float(np.sum(weights * np.asarray(durations))),
        len(durations),
        float(effective_hits),
    )


def first_passage_samples(
    segments,
    source,
    target,
    frame_interval,
    require_source_entry=True,
):
    entry_points = []
    durations = []
    observed = []
    weights = []
    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        trajectory = segments.frames[start:stop]
        in_source = source.contains(trajectory)
        in_target = target.contains(trajectory)
        if require_source_entry:
            source_indices = np.flatnonzero(
                in_source & np.concatenate([[True], ~in_source[:-1]])
            )
        else:
            source_indices = np.flatnonzero(in_source)
        if source_indices.size == 0:
            continue
        source_weight = segment_weight / source_indices.size
        for source_index in source_indices:
            hits = np.flatnonzero(in_target[source_index + 1 :])
            if hits.size:
                duration = (hits[0] + 1) * frame_interval
                hit = True
            else:
                duration = (trajectory.shape[0] - source_index - 1) * frame_interval
                hit = False
            if duration <= 0:
                continue
            entry_points.append(trajectory[source_index])
            durations.append(duration)
            observed.append(hit)
            weights.append(source_weight)
    if not durations:
        raise ValueError("No source entries were observed.")
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    return FirstPassageSamples(
        entry_points=np.asarray(entry_points, dtype=float),
        weights=weights,
        durations=np.asarray(durations, dtype=float),
        observed=np.asarray(observed, dtype=bool),
    )


def kaplan_meier_restricted_mean(samples: FirstPassageSamples):
    order = np.argsort(samples.durations)
    times = samples.durations[order]
    events = samples.observed[order]
    weights = samples.weights[order] / samples.weights.sum()
    unique_times = np.unique(times)
    survival = 1.0
    previous_time = 0.0
    restricted_mean = 0.0
    for time in unique_times:
        restricted_mean += survival * (time - previous_time)
        at_risk = weights[times >= time].sum()
        if at_risk > 0:
            event_weight = weights[(times == time) & events].sum()
            survival *= max(0.0, 1.0 - event_weight / at_risk)
        previous_time = time
    return KaplanMeierEstimate(
        restricted_mean=float(restricted_mean),
        max_time=float(unique_times[-1]),
        tail_survival=float(survival),
        observed_fraction=samples.observed_fraction,
        effective_sample_size=samples.effective_sample_size,
    )


def calibrate_diffusion_scale(
    raw_variational_mfpt,
    empirical_mfpt,
    empirical_hits,
    empirical_effective_hits,
):
    if raw_variational_mfpt <= 0 or empirical_mfpt <= 0:
        raise ValueError("MFPTs must be positive.")
    return MfptCalibration(
        raw_variational_mfpt=float(raw_variational_mfpt),
        empirical_mfpt=float(empirical_mfpt),
        diffusion_scale=float(raw_variational_mfpt / empirical_mfpt),
        empirical_hits=int(empirical_hits),
        empirical_effective_hits=float(empirical_effective_hits),
    )
