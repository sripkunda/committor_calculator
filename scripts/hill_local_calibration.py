from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from committor_calculator import (
    BoxState,
    CosineTensorBasis,
    EllipseState,
    PeriodicFourierBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_gexf_segments,
    solve_committor,
    solve_mfpt,
    transition_pairs,
)
from committor_calculator.reference import (
    build_reversible_grid_generator,
    solve_reference_committor,
    solve_reference_mfpt,
    weighted_state_average,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE_ROOT / "results"
DOUBLE_DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
DOUBLE_BETA = 1.1
ALANINE_DOMAIN = np.array([[-180.0, 180.0], [-180.0, 180.0]])
ALANINE_PERIODS = np.array([360.0, 360.0])


def double_potential(x, y):
    return (
        3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
        - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
        - 5 * np.exp(-(x - 1) ** 2 - y**2)
        - 5 * np.exp(-(x + 1) ** 2 - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


def weighted_average(values, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sum(weights * np.asarray(values, dtype=float)))


def nearest_values(reference_points, reference_values, query_points, chunk=5000):
    output = np.empty(query_points.shape[0], dtype=float)
    for start in range(0, query_points.shape[0], chunk):
        stop = min(start + chunk, query_points.shape[0])
        distances = np.sum(
            (query_points[start:stop, None, :] - reference_points[None, :, :]) ** 2,
            axis=2,
        )
        output[start:stop] = reference_values[np.argmin(distances, axis=1)]
    return output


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
        "mean_q_on_exits": reactive_exit_probability,
        "hill_rate": float(hill_rate),
        "hill_mfpt": float(hill_mfpt),
        "variational_mfpt": float(variational_mfpt),
        "scale": float(variational_mfpt / hill_mfpt),
        "q_exit_quantiles": np.quantile(q_exit, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    }


def double_well_experiment():
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged.gexf",
        PACKAGE_ROOT / "cache" / "double_well_segments.npz",
    )
    pairs = transition_pairs(segments, lag_steps=1, domain=DOUBLE_DOMAIN)
    pairs = pairs.weighted_resample(320_000, seed=17)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=1.0,
        bins=(56, 49),
        domain=DOUBLE_DOMAIN,
        smooth_sigma=0.75,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=160_000, seed=31)
    basis = CosineTensorBasis(DOUBLE_DOMAIN, (10, 8))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)
    left = minimize(lambda z: double_potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: double_potential(z[0], z[1]), [1.0, 0.0]).x
    state_a = BoxState.from_center(left, 0.2, name="A")
    state_b = BoxState.from_center(right, 0.2, name="B")

    ref_gen, ref_points, ref_pi, _, _ = build_reversible_grid_generator(
        double_potential,
        DOUBLE_DOMAIN,
        shape=(140, 140),
        diffusion=1.0,
        beta=DOUBLE_BETA,
    )
    ref_to_a = solve_reference_mfpt(ref_gen, ref_points, state_a)
    ref_to_b = solve_reference_mfpt(ref_gen, ref_points, state_b)
    ref_q_ab = solve_reference_committor(ref_gen, ref_points, state_a, state_b)
    reference_scale = 0.5 * (
        16.287122058221907 / weighted_state_average(ref_to_a, ref_points, ref_pi, state_b)
        + 16.226730480083923 / weighted_state_average(ref_to_b, ref_points, ref_pi, state_a)
    )

    candidate_pairs = [
        (
            "left well to left shoulder",
            BoxState.from_center(left, 0.35, "source"),
            BoxState.from_center([-0.55, 0.05], 0.30, "target"),
        ),
        (
            "left shoulder to saddle",
            BoxState.from_center([-0.65, 0.0], 0.30, "source"),
            BoxState.from_center([0.0, 0.45], 0.30, "target"),
        ),
        (
            "saddle to right shoulder",
            BoxState.from_center([0.0, 0.45], 0.30, "source"),
            BoxState.from_center([0.65, 0.0], 0.30, "target"),
        ),
        (
            "right shoulder to right well",
            BoxState.from_center([0.55, 0.05], 0.30, "source"),
            BoxState.from_center(right, 0.35, "target"),
        ),
        (
            "left shoulder to right shoulder",
            BoxState.from_center([-0.65, 0.0], 0.30, "source"),
            BoxState.from_center([0.65, 0.0], 0.30, "target"),
        ),
    ]
    results = []
    reference_results = []
    for label, source, target in candidate_pairs:
        q_solution = solve_committor(
            model,
            basis,
            source,
            target,
            ridge=1e-4,
            boundary_penalty=1e5,
            regularization_matrix=basis.roughness_penalty(power=1),
        )
        t_solution = solve_mfpt(
            model,
            basis,
            target,
            q_points,
            q_weights,
            ridge=1e-4,
            boundary_penalty=1e5,
            regularization_matrix=basis.roughness_penalty(power=1),
        )
        results.append(
            hill_scale_for_pair(
                label,
                segments,
                source,
                target,
                lambda points, sol=q_solution: sol.evaluate(basis, points),
                lambda points, sol=t_solution: sol.evaluate(basis, points),
            )
        )
        ref_t = solve_reference_mfpt(ref_gen, ref_points, target)
        ref_q = solve_reference_committor(ref_gen, ref_points, source, target)
        reference_results.append(
            hill_scale_for_pair(
                label,
                segments,
                source,
                target,
                lambda points, values=ref_q: nearest_values(ref_points, values, points),
                lambda points, values=ref_t: nearest_values(ref_points, values, points),
            )
        )
    return {
        "reference_metastable_scale": reference_scale,
        "learned_pairs": results,
        "reference_pde_pairs": reference_results,
    }


def alanine_experiment():
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged_alanine_dipeptide.gexf",
        PACKAGE_ROOT / "cache" / "alanine_segments.npz",
        periods=ALANINE_PERIODS,
    )
    pairs = transition_pairs(segments, lag_steps=1)
    pairs = pairs.weighted_resample(320_000, seed=23)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=1.0,
        bins=(72, 72),
        domain=ALANINE_DOMAIN,
        smooth_sigma=0.75,
        periodic=(True, True),
        periods=ALANINE_PERIODS,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=180_000, seed=29)
    basis = PeriodicFourierBasis(ALANINE_PERIODS, (6, 6))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)
    radius = np.array([20.0, 20.0])
    candidate_pairs = [
        (
            "C7eq phi shoulder",
            EllipseState([-125.0, 120.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-80.0, 120.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "C7eq psi shoulder",
            EllipseState([-102.5, 95.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-102.5, 145.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "alpha phi shoulder",
            EllipseState([-100.0, -60.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-60.0, -60.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "C7ax psi shoulder",
            EllipseState([70.0, -105.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([70.0, -45.0], radius, "target", periods=ALANINE_PERIODS),
        ),
    ]
    results = []
    for label, source, target in candidate_pairs:
        q_solution = solve_committor(
            model,
            basis,
            source,
            target,
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
        )
        t_solution = solve_mfpt(
            model,
            basis,
            target,
            q_points,
            q_weights,
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
        )
        results.append(
            hill_scale_for_pair(
                label,
                segments,
                source,
                target,
                lambda points, sol=q_solution: sol.evaluate(basis, points),
                lambda points, sol=t_solution: sol.evaluate(basis, points),
            )
        )
    return results


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = {
        "double_well": double_well_experiment(),
        "alanine": alanine_experiment(),
    }
    path = RESULTS / "hill_local_calibration.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
