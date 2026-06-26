from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from committor_calculator import (
    BoxState,
    PeriodicFourierBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_gexf_segments,
    load_lineage_dat_segments,
    solve_committor,
    solve_mfpt,
    transition_pairs,
)
from hill_committor_rates import evaluate_hill_rate


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE_ROOT / "results"
PERIODS = np.array([360.0, 360.0])
DOMAIN = np.array([[-180.0, 180.0], [-180.0, 180.0]])

PAPER_STATES = {
    "alpha_R": BoxState([-120.0, -100.0], [0.0, 50.0], "alpha_R"),
    "PII": BoxState([-120.0, 100.0], [0.0, 180.0], "PII"),
    "alpha_L": BoxState([0.0, -50.0], [120.0, 100.0], "alpha_L"),
}


def weighted_state_average(values, points, weights, state):
    mask = state.contains(points)
    state_weights = weights[mask]
    state_weights = state_weights / state_weights.sum()
    return float(np.sum(state_weights * values[mask]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph",
        default="lineage_graph_merged_alanine_dipeptide.gexf",
        help="GEXF graph file relative to the project root.",
    )
    parser.add_argument(
        "--tag",
        default="merged",
        help="Output tag used in cache/result filenames.",
    )
    parser.add_argument(
        "--dat",
        nargs="*",
        default=None,
        help="Raw lineage .dat files. If provided, these override --graph.",
    )
    args = parser.parse_args()
    if args.dat:
        segments = load_lineage_dat_segments(
            [PROJECT / path for path in args.dat],
            PACKAGE_ROOT / "cache" / f"alanine_segments_{args.tag}.npz",
            periods=PERIODS,
        )
    else:
        segments = load_gexf_segments(
            PROJECT / args.graph,
            PACKAGE_ROOT / "cache" / f"alanine_segments_{args.tag}.npz",
            periods=PERIODS,
        )
    pairs = transition_pairs(segments, lag_steps=1)
    pairs = pairs.weighted_resample(320_000, seed=23)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=1.0,
        bins=(72, 72),
        domain=DOMAIN,
        smooth_sigma=0.75,
        periodic=(True, True),
        periods=PERIODS,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=180_000, seed=29)
    basis = PeriodicFourierBasis(PERIODS, (6, 6))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)
    output = {}
    for source_name, target_name in (
        ("alpha_R", "PII"),
        ("PII", "alpha_R"),
        ("alpha_L", "alpha_R"),
        ("alpha_R", "alpha_L"),
        ("alpha_L", "PII"),
        ("PII", "alpha_L"),
    ):
        source = PAPER_STATES[source_name]
        target = PAPER_STATES[target_name]
        mfpt_solution = solve_mfpt(
            model,
            basis,
            target,
            q_points,
            q_weights,
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
        )
        raw_values = mfpt_solution.evaluate(basis, pairs.start)
        raw_mfpt_ps = weighted_state_average(raw_values, pairs.start, pairs.weights, source)
        committor = solve_committor(
            model,
            basis,
            source,
            target,
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
        )
        hill = evaluate_hill_rate(
            segments,
            source,
            target,
            lambda points, sol=committor: sol.evaluate(basis, points),
            frame_interval=1.0,
        )
        output[f"{source_name}_to_{target_name}"] = {
            "raw_variational_mfpt_ps": raw_mfpt_ps,
            "raw_variational_rate_ns^-1": 1000.0 / raw_mfpt_ps,
            "boundary_rmse_mfpt": mfpt_solution.boundary_rmse,
            "boundary_rmse_committor": committor.boundary_rmse,
            "hill_mfpt_ps": hill.get("mfpt"),
            "hill_rate_ns^-1": 1000.0 * hill.get("rate", np.nan),
            "hill_exit_count": hill.get("exit_count"),
            "hill_mean_q_on_exits": hill.get("mean_q_on_exits"),
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"alanine_paper_state_rates_{args.tag}.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
