from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from committor_calculator import (
    BoxState,
    CosineTensorBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_gexf_segments,
    solve_committor,
    transition_pairs,
)
from committor_calculator.diagnostics import weighted_correlation, weighted_rmse
from committor_calculator.reference import (
    build_reversible_grid_generator,
    solve_reference_committor,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
BETA = 1.1
FRAME_INTERVAL = 1.0


def potential(x, y):
    return (
        3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
        - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
        - 5 * np.exp(-(x - 1) ** 2 - y**2)
        - 5 * np.exp(-(x + 1) ** 2 - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


def main():
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged.gexf",
        PACKAGE_ROOT / "cache" / "double_well_segments.npz",
    )
    pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
    pairs = pairs.weighted_resample(250_000, seed=17)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=FRAME_INTERVAL,
        bins=(56, 49),
        domain=DOMAIN,
        smooth_sigma=1.2,
    )
    quadrature_points, quadrature_weights = empirical_quadrature(
        pairs, size=120_000, seed=31
    )
    left = minimize(lambda z: potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: potential(z[0], z[1]), [1.0, 0.0]).x
    reference_generator, points, stationary, _, _ = (
        build_reversible_grid_generator(
            potential, DOMAIN, shape=(140, 140), diffusion=1.0, beta=BETA
        )
    )

    output = []
    for orders in ((6, 5), (8, 6), (10, 8)):
        basis = CosineTensorBasis(DOMAIN, orders)
        model = build_dirichlet_model(
            quadrature_points, quadrature_weights, basis, diffusion
        )
        for ridge in (1e-4, 1e-3):
            for side in (0.1, 0.2, 0.4):
                state_a = BoxState.from_center(left, side, name="A")
                state_b = BoxState.from_center(right, side, name="B")
                solution = solve_committor(
                    model,
                    basis,
                    state_a,
                    state_b,
                    ridge=ridge,
                    boundary_penalty=1e5,
                    regularization_matrix=basis.roughness_penalty(power=1),
                )
                reference = solve_reference_committor(
                    reference_generator, points, state_a, state_b
                )
                learned = np.clip(solution.evaluate(basis, points), 0.0, 1.0)
                result = {
                    "orders": orders,
                    "ridge": ridge,
                    "side": side,
                    "boundary_rmse": solution.boundary_rmse,
                    "rmse": weighted_rmse(learned, reference, stationary),
                    "correlation": weighted_correlation(
                        learned, reference, stationary
                    ),
                    "raw_min": float(solution.evaluate(basis, points).min()),
                    "raw_max": float(solution.evaluate(basis, points).max()),
                }
                output.append(result)
                print(json.dumps(result), flush=True)

    result_file = PACKAGE_ROOT / "results" / "double_well_committor.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
