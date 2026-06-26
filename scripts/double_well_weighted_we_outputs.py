from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from committor_calculator import (
    BoxState,
    CosineTensorBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_lineage_dat_segments,
    solve_committor,
    solve_mfpt,
    transition_pairs,
)
from committor_calculator.diagnostics import weighted_correlation, weighted_rmse
from committor_calculator.reference import (
    build_reversible_grid_generator,
    solve_reference_committor,
    solve_reference_mfpt,
    weighted_state_average,
)
from hill_local_calibration import hill_scale_for_pair


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE_ROOT / "results"
DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
BETA = 1.1


def parse_args():
    parser = argparse.ArgumentParser(
        description="Variational double-well committor/MFPT from weighted lineage .dat files."
    )
    parser.add_argument(
        "--data-dir",
        default="inputs/DW/we",
        help="Directory containing lineage_0.dat ... lineage_3.dat.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Bias reweighting beta used when files have '# Columns: x y dV'.",
    )
    parser.add_argument(
        "--tag",
        default="double_well_weighted_we",
        help="Prefix for cache, summary, and plot outputs.",
    )
    return parser.parse_args()


def potential(x, y):
    return (
        3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
        - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
        - 5 * np.exp(-(x - 1) ** 2 - y**2)
        - 5 * np.exp(-(x + 1) ** 2 - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


def state_average(values, points, weights, state):
    mask = state.contains(points)
    state_weights = weights[mask]
    state_weights = state_weights / state_weights.sum()
    return float(np.sum(state_weights * values[mask]))


def main():
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    data_dir = PROJECT / args.data_dir
    data_paths = [data_dir / f"lineage_{index}.dat" for index in range(4)]
    segments = load_lineage_dat_segments(
        data_paths,
        cache_path=PACKAGE_ROOT / "cache" / f"{args.tag}_segments_beta_{args.beta:g}.npz",
        beta=args.beta,
    )
    pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
    pairs = pairs.weighted_resample(360_000, seed=17)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=1.0,
        bins=(56, 49),
        domain=DOMAIN,
        smooth_sigma=0.75,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=180_000, seed=31)
    basis = CosineTensorBasis(DOMAIN, (10, 8))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)
    left = minimize(lambda z: potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: potential(z[0], z[1]), [1.0, 0.0]).x
    state_a = BoxState.from_center(left, 0.2, name="A")
    state_b = BoxState.from_center(right, 0.2, name="B")

    ref_gen, ref_points, ref_pi, ref_x, ref_y = build_reversible_grid_generator(
        potential, DOMAIN, shape=(140, 140), diffusion=1.0, beta=BETA
    )
    ref_q = solve_reference_committor(ref_gen, ref_points, state_a, state_b)
    ref_to_a = solve_reference_mfpt(ref_gen, ref_points, state_a)
    ref_to_b = solve_reference_mfpt(ref_gen, ref_points, state_b)
    regularizer = basis.roughness_penalty(power=1)

    committor = solve_committor(
        model,
        basis,
        state_a,
        state_b,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=regularizer,
    )
    learned_q_raw = committor.evaluate(basis, ref_points)
    learned_q = np.clip(learned_q_raw, 0.0, 1.0)

    t_to_a = solve_mfpt(
        model,
        basis,
        state_a,
        q_points,
        q_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=regularizer,
    )
    t_to_b = solve_mfpt(
        model,
        basis,
        state_b,
        q_points,
        q_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=regularizer,
    )
    raw_to_a = t_to_a.evaluate(basis, ref_points)
    raw_to_b = t_to_b.evaluate(basis, ref_points)
    raw_b_to_a = weighted_state_average(raw_to_a, ref_points, ref_pi, state_b)
    raw_a_to_b = weighted_state_average(raw_to_b, ref_points, ref_pi, state_a)
    ref_b_to_a = weighted_state_average(ref_to_a, ref_points, ref_pi, state_b)
    ref_a_to_b = weighted_state_average(ref_to_b, ref_points, ref_pi, state_a)
    reference_scale = 0.5 * (raw_b_to_a / ref_b_to_a + raw_a_to_b / ref_a_to_b)

    hill_pairs = []
    channel_pairs = [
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
            "left shoulder to right shoulder",
            BoxState.from_center([-0.65, 0.0], 0.30, "source"),
            BoxState.from_center([0.65, 0.0], 0.30, "target"),
        ),
    ]
    for label, source, target in channel_pairs:
        q_solution = solve_committor(
            model,
            basis,
            source,
            target,
            ridge=1e-4,
            boundary_penalty=1e5,
            regularization_matrix=regularizer,
        )
        t_solution = solve_mfpt(
            model,
            basis,
            target,
            q_points,
            q_weights,
            ridge=1e-4,
            boundary_penalty=1e5,
            regularization_matrix=regularizer,
        )
        hill_pairs.append(
            hill_scale_for_pair(
                label,
                segments,
                source,
                target,
                lambda points, sol=q_solution: sol.evaluate(basis, points),
                lambda points, sol=t_solution: sol.evaluate(basis, points),
            )
        )

    hill_scales = {result["label"]: result["scale"] for result in hill_pairs}
    hill_scale = float(hill_scales["saddle to right shoulder"])
    broad_hill_scale = float(hill_scales["left shoulder to right shoulder"])
    median_hill_scale = float(np.median([hill_scale, broad_hill_scale]))
    summary = {
        "data": {
            "segments": int(segments.n_segments),
            "data_dir": str(data_dir),
            "has_bias_reweighting": segments.frame_weights is not None,
            "bias_beta": float(args.beta),
            "iteration_weight_sums": {
                str(iteration): float(segments.weights[segments.iterations == iteration].sum())
                for iteration in (1, 2, 3, 10, 50, 100)
            },
        },
        "committor": {
            "rmse": weighted_rmse(learned_q, ref_q, ref_pi),
            "correlation": weighted_correlation(learned_q, ref_q, ref_pi),
            "boundary_rmse": committor.boundary_rmse,
            "raw_min": float(learned_q_raw.min()),
            "raw_max": float(learned_q_raw.max()),
        },
        "mfpt": {
            "raw_b_to_a": raw_b_to_a,
            "raw_a_to_b": raw_a_to_b,
            "reference_b_to_a": ref_b_to_a,
            "reference_a_to_b": ref_a_to_b,
            "reference_scale": reference_scale,
            "reference_scaled_b_to_a": raw_b_to_a / reference_scale,
            "reference_scaled_a_to_b": raw_a_to_b / reference_scale,
            "hill_scale": hill_scale,
            "hill_scale_label": "saddle to right shoulder",
            "hill_scaled_b_to_a": raw_b_to_a / hill_scale,
            "hill_scaled_a_to_b": raw_a_to_b / hill_scale,
            "hill_scaled_rate_b_to_a": hill_scale / raw_b_to_a,
            "hill_scaled_rate_a_to_b": hill_scale / raw_a_to_b,
            "broad_hill_scale": broad_hill_scale,
            "broad_hill_scale_label": "left shoulder to right shoulder",
            "broad_hill_scaled_b_to_a": raw_b_to_a / broad_hill_scale,
            "broad_hill_scaled_a_to_b": raw_a_to_b / broad_hill_scale,
            "median_hill_scale": median_hill_scale,
            "median_hill_scaled_b_to_a": raw_b_to_a / median_hill_scale,
            "median_hill_scaled_a_to_b": raw_a_to_b / median_hill_scale,
        },
        "hill_local_pairs": hill_pairs,
    }
    (RESULTS / f"{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_outputs(
        ref_x,
        ref_y,
        ref_q.reshape(ref_x.shape),
        learned_q.reshape(ref_x.shape),
        ref_to_a.reshape(ref_x.shape),
        raw_to_a.reshape(ref_x.shape) / hill_scale,
        ref_to_b.reshape(ref_x.shape),
        raw_to_b.reshape(ref_x.shape) / hill_scale,
        summary,
        args.tag,
    )
    print(json.dumps(summary, indent=2))


def plot_outputs(
    x_grid,
    y_grid,
    ref_q,
    learned_q,
    ref_a,
    scaled_a,
    ref_b,
    scaled_b,
    summary,
    tag,
):
    extent = [DOMAIN[0, 0], DOMAIN[0, 1], DOMAIN[1, 0], DOMAIN[1, 1]]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    panels = [
        (ref_q, "reference committor", "RdBu_r", 0.0, 1.0),
        (learned_q, f"learned committor\ncorr={summary['committor']['correlation']:.4f}", "RdBu_r", 0.0, 1.0),
        (learned_q - ref_q, "committor difference", "coolwarm", -0.2, 0.2),
        (ref_a, "reference MFPT to A", "magma", 0.0, np.nanpercentile(ref_a, 98)),
        (scaled_a, f"Hill-scaled MFPT to A\nB->A={summary['mfpt']['hill_scaled_b_to_a']:.3f}", "magma", 0.0, np.nanpercentile(ref_a, 98)),
        (scaled_a - ref_a, "MFPT to A difference", "coolwarm", -1.0, 1.0),
    ]
    for ax, (field, title, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = ax.imshow(field.T, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle("Weighted WE double-well committor and MFPT", fontsize=14, fontweight="bold")
    fig.savefig(RESULTS / f"{tag}_outputs.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    panels = [
        (ref_b, "reference MFPT to B", "magma", 0.0, np.nanpercentile(ref_b, 98)),
        (scaled_b, f"Hill-scaled MFPT to B\nA->B={summary['mfpt']['hill_scaled_a_to_b']:.3f}", "magma", 0.0, np.nanpercentile(ref_b, 98)),
        (scaled_b - ref_b, "MFPT to B difference", "coolwarm", -1.0, 1.0),
    ]
    for ax, (field, title, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = ax.imshow(field.T, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.savefig(RESULTS / f"{tag}_mfpt_to_b.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
