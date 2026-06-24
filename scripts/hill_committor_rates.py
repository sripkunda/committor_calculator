from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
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
ALANINE_STATE_A = EllipseState(
    [-102.5, 117.5], [47.5, 67.5], "C7eq", periods=ALANINE_PERIODS
)
ALANINE_STATE_B = EllipseState(
    [70.0, -75.0], [20.0, 40.0], "C7ax", periods=ALANINE_PERIODS
)


def double_potential(x, y):
    return (
        3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
        - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
        - 5 * np.exp(-(x - 1) ** 2 - y**2)
        - 5 * np.exp(-(x + 1) ** 2 - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


def evaluate_hill_rate(
    segments,
    source,
    target,
    committor_function,
    frame_interval=1.0,
    require_previous_outside=True,
):
    exit_points = []
    exit_weights = []
    occupancy_time = 0.0
    exit_flux = 0.0
    for index, segment_weight in enumerate(segments.weights):
        start = segments.offsets[index]
        stop = segments.offsets[index + 1]
        trajectory = segments.frames[start:stop]
        if trajectory.shape[0] < 2:
            continue
        in_source = source.contains(trajectory)
        interval_weight = segment_weight / (trajectory.shape[0] - 1)
        occupancy_time += interval_weight * frame_interval * np.sum(in_source[:-1])
        exits = in_source[:-1] & (~in_source[1:])
        if require_previous_outside:
            entered_or_started = in_source[:-1] & np.concatenate(
                [[True], ~in_source[:-2]]
            )
            valid = np.zeros_like(exits)
            active = False
            for i in range(exits.size):
                if entered_or_started[i]:
                    active = True
                if exits[i] and active:
                    valid[i] = True
                    active = False
            exits = valid
        if np.any(exits):
            weights = np.full(np.sum(exits), interval_weight)
            exit_points.append(trajectory[1:][exits])
            exit_weights.append(weights)
            exit_flux += interval_weight * np.sum(exits)
    if not exit_points or occupancy_time <= 0:
        return {
            "error": "No exits or no source occupancy observed.",
            "source_occupancy_time": occupancy_time,
        }
    exit_points = np.vstack(exit_points)
    exit_weights = np.concatenate(exit_weights)
    exit_probabilities = np.clip(committor_function(exit_points), 0.0, 1.0)
    mean_reactive_probability = float(
        np.sum(exit_weights * exit_probabilities) / np.sum(exit_weights)
    )
    exit_rate = float(exit_flux / occupancy_time)
    rate = exit_rate * mean_reactive_probability
    return {
        "source_occupancy_time": float(occupancy_time),
        "exit_flux": float(exit_flux),
        "exit_rate": exit_rate,
        "exit_count": int(exit_points.shape[0]),
        "effective_exit_count": float(
            1.0 / np.sum((exit_weights / exit_weights.sum()) ** 2)
        ),
        "mean_q_on_exits": mean_reactive_probability,
        "rate": rate,
        "mfpt": float(1.0 / rate) if rate > 0 else float("inf"),
        "exit_q_quantiles": np.quantile(
            exit_probabilities, [0.05, 0.25, 0.5, 0.75, 0.95]
        ).tolist(),
    }


def solve_double_committor():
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
    solution = solve_committor(
        model,
        basis,
        state_a,
        state_b,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=basis.roughness_penalty(power=1),
    )

    ref_gen, ref_points, ref_pi, _, _ = build_reversible_grid_generator(
        double_potential,
        DOUBLE_DOMAIN,
        shape=(140, 140),
        diffusion=1.0,
        beta=DOUBLE_BETA,
    )
    ref_q = solve_reference_committor(ref_gen, ref_points, state_a, state_b)
    ref_to_a = solve_reference_mfpt(ref_gen, ref_points, state_a)
    ref_to_b = solve_reference_mfpt(ref_gen, ref_points, state_b)
    reference_rates = {
        "B_to_A_mfpt": weighted_state_average(ref_to_a, ref_points, ref_pi, state_b),
        "A_to_B_mfpt": weighted_state_average(ref_to_b, ref_points, ref_pi, state_a),
    }
    reference_rates["B_to_A_rate"] = 1.0 / reference_rates["B_to_A_mfpt"]
    reference_rates["A_to_B_rate"] = 1.0 / reference_rates["A_to_B_mfpt"]

    def learned_q(points):
        return solution.evaluate(basis, points)

    def reference_q(points):
        indices = nearest_indices(ref_points, points)
        return ref_q[indices]

    results = {
        "learned_A_to_B": evaluate_hill_rate(
            segments, state_a, state_b, learned_q, frame_interval=1.0
        ),
        "learned_B_to_A": evaluate_hill_rate(
            segments,
            state_b,
            state_a,
            lambda points: 1.0 - learned_q(points),
            frame_interval=1.0,
        ),
        "reference_committor_A_to_B": evaluate_hill_rate(
            segments, state_a, state_b, reference_q, frame_interval=1.0
        ),
        "reference_committor_B_to_A": evaluate_hill_rate(
            segments,
            state_b,
            state_a,
            lambda points: 1.0 - reference_q(points),
            frame_interval=1.0,
        ),
        "reference_pde": reference_rates,
    }
    return results


def solve_alanine_committor():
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
    solution = solve_committor(
        model,
        basis,
        ALANINE_STATE_A,
        ALANINE_STATE_B,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=17,
    )

    def q(points):
        return solution.evaluate(basis, points)

    results = {
        "learned_A_to_B": evaluate_hill_rate(
            segments, ALANINE_STATE_A, ALANINE_STATE_B, q, frame_interval=1.0
        ),
        "learned_B_to_A": evaluate_hill_rate(
            segments,
            ALANINE_STATE_B,
            ALANINE_STATE_A,
            lambda points: 1.0 - q(points),
            frame_interval=1.0,
        ),
    }
    return results


def nearest_indices(reference_points, query_points, chunk=5000):
    output = np.empty(query_points.shape[0], dtype=int)
    for start in range(0, query_points.shape[0], chunk):
        stop = min(start + chunk, query_points.shape[0])
        distances = np.sum(
            (query_points[start:stop, None, :] - reference_points[None, :, :]) ** 2,
            axis=2,
        )
        output[start:stop] = np.argmin(distances, axis=1)
    return output


def plot_summary(results):
    labels = []
    rates = []
    for system in ("double_well", "alanine"):
        for direction in ("learned_A_to_B", "learned_B_to_A"):
            result = results[system][direction]
            labels.append(f"{system}\n{direction.replace('learned_', '')}")
            rates.append(result.get("rate", np.nan))
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar(labels, rates, color=["#4477aa", "#66ccee", "#228833", "#ccbb44"])
    ax.set_ylabel("Hill rate, per frame")
    ax.set_title("Committor-Hill rate estimates")
    ax.tick_params(axis="x", labelrotation=20)
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "hill_committor_rates.png", dpi=180)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = {
        "double_well": solve_double_committor(),
        "alanine": solve_alanine_committor(),
    }
    (RESULTS / "hill_committor_rates.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    plot_summary(output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
