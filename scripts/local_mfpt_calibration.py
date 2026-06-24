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
    first_passage_samples,
    kaplan_meier_restricted_mean,
    load_gexf_segments,
    solve_mfpt,
    transition_pairs,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE_ROOT / "results"
DOUBLE_DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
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


def calibration_result(
    label,
    segments,
    model,
    basis,
    source,
    target,
    quadrature_points,
    quadrature_weights,
):
    samples = first_passage_samples(
        segments,
        source,
        target,
        frame_interval=1.0,
        require_source_entry=True,
    )
    km = kaplan_meier_restricted_mean(samples)
    solution = solve_mfpt(
        model,
        basis,
        target,
        quadrature_points,
        quadrature_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=15,
        regularization_matrix=(
            basis.roughness_penalty(power=1)
            if hasattr(basis, "roughness_penalty")
            else None
        ),
    )
    values = solution.evaluate(basis, samples.entry_points)
    variational_mfpt = weighted_average(values, samples.weights)
    return {
        "label": label,
        "n_entries": int(samples.durations.size),
        "effective_entries": samples.effective_sample_size,
        "observed_fraction": km.observed_fraction,
        "km_restricted_mean": km.restricted_mean,
        "km_tail_survival": km.tail_survival,
        "km_max_time": km.max_time,
        "variational_mfpt": variational_mfpt,
        "scale": variational_mfpt / km.restricted_mean,
        "boundary_rmse": solution.boundary_rmse,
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
    quadrature_points, quadrature_weights = empirical_quadrature(
        pairs, size=160_000, seed=31
    )
    basis = CosineTensorBasis(DOUBLE_DOMAIN, (10, 8))
    model = build_dirichlet_model(
        quadrature_points, quadrature_weights, basis, diffusion
    )
    left = minimize(lambda z: double_potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: double_potential(z[0], z[1]), [1.0, 0.0]).x
    candidates = [
        (
            "left local x step",
            BoxState.from_center(left + [-0.25, 0.0], 0.25, name="source"),
            BoxState.from_center(left + [0.25, 0.0], 0.25, name="target"),
        ),
        (
            "left local y step",
            BoxState.from_center(left + [0.0, -0.22], 0.25, name="source"),
            BoxState.from_center(left + [0.0, 0.22], 0.25, name="target"),
        ),
        (
            "right local x step",
            BoxState.from_center(right + [0.25, 0.0], 0.25, name="source"),
            BoxState.from_center(right + [-0.25, 0.0], 0.25, name="target"),
        ),
        (
            "right local y step",
            BoxState.from_center(right + [0.0, -0.22], 0.25, name="source"),
            BoxState.from_center(right + [0.0, 0.22], 0.25, name="target"),
        ),
    ]
    return [
        calibration_result(
            label,
            segments,
            model,
            basis,
            source,
            target,
            quadrature_points,
            quadrature_weights,
        )
        for label, source, target in candidates
    ]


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
    quadrature_points, quadrature_weights = empirical_quadrature(
        pairs, size=180_000, seed=29
    )
    basis = PeriodicFourierBasis(ALANINE_PERIODS, (6, 6))
    model = build_dirichlet_model(
        quadrature_points, quadrature_weights, basis, diffusion
    )
    radius = np.array([18.0, 18.0])
    candidates = [
        (
            "C7eq phi local",
            EllipseState([-125.0, 120.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-80.0, 120.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "C7eq psi local",
            EllipseState([-102.5, 95.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-102.5, 145.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "alpha phi local",
            EllipseState([-100.0, -60.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([-60.0, -60.0], radius, "target", periods=ALANINE_PERIODS),
        ),
        (
            "C7ax psi local",
            EllipseState([70.0, -105.0], radius, "source", periods=ALANINE_PERIODS),
            EllipseState([70.0, -45.0], radius, "target", periods=ALANINE_PERIODS),
        ),
    ]
    results = []
    for label, source, target in candidates:
        try:
            results.append(
                calibration_result(
                    label,
                    segments,
                    model,
                    basis,
                    source,
                    target,
                    quadrature_points,
                    quadrature_weights,
                )
            )
        except ValueError as exc:
            results.append({"label": label, "error": str(exc)})
    return results


def main():
    output = {
        "double_well": double_well_experiment(),
        "alanine": alanine_experiment(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "local_mfpt_calibration.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
