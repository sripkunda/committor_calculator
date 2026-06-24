from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from committor_calculator import (
    EllipseState,
    PeriodicFourierBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_gexf_segments,
    solve_committor,
    transition_pairs,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PERIODS = np.array([360.0, 360.0])
DOMAIN = np.array([[-180.0, 180.0], [-180.0, 180.0]])
FRAME_INTERVAL = 1.0
STATE_A = EllipseState(
    [-102.5, 117.5], [47.5, 67.5], "C7eq", periods=PERIODS
)
STATE_B = EllipseState(
    [70.0, -75.0], [20.0, 40.0], "C7ax", periods=PERIODS
)


def main():
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged_alanine_dipeptide.gexf",
        PACKAGE_ROOT / "cache" / "alanine_segments.npz",
        periods=PERIODS,
    )
    pairs = transition_pairs(segments, lag_steps=1)
    pairs = pairs.weighted_resample(250_000, seed=23)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=FRAME_INTERVAL,
        bins=(72, 72),
        domain=DOMAIN,
        smooth_sigma=0.75,
        periodic=(True, True),
        periods=PERIODS,
    )
    quadrature_points, quadrature_weights = empirical_quadrature(
        pairs, size=140_000, seed=29
    )
    axis = np.linspace(-180.0, 180.0, 181)
    phi, psi = np.meshgrid(axis, axis, indexing="ij")
    grid = np.column_stack([phi.ravel(), psi.ravel()])
    output = []
    for order in (4, 5, 6, 7):
        basis = PeriodicFourierBasis(PERIODS, (order, order))
        model = build_dirichlet_model(
            quadrature_points, quadrature_weights, basis, diffusion
        )
        for ridge in (1e-4, 1e-3, 1e-2):
            solution = solve_committor(
                model,
                basis,
                STATE_A,
                STATE_B,
                ridge=ridge,
                boundary_penalty=1e5,
                boundary_resolution=17,
            )
            values = solution.evaluate(basis, grid)
            q0 = np.clip(solution.evaluate(basis, pairs.start), 0.0, 1.0)
            q1 = np.clip(solution.evaluate(basis, pairs.stop), 0.0, 1.0)
            outside = ~(
                STATE_A.contains(pairs.start) | STATE_B.contains(pairs.start)
            )
            consistency = np.sqrt(
                np.average(
                    (q1[outside] - q0[outside]) ** 2,
                    weights=pairs.weights[outside],
                )
            )
            result = {
                "order": order,
                "ridge": ridge,
                "boundary_rmse": solution.boundary_rmse,
                "raw_min": float(values.min()),
                "raw_max": float(values.max()),
                "outside_fraction": float(
                    np.mean((values < 0.0) | (values > 1.0))
                ),
                "one_step_rms": float(consistency),
            }
            output.append(result)
            print(json.dumps(result), flush=True)

    result_file = PACKAGE_ROOT / "results" / "alanine_committor.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
