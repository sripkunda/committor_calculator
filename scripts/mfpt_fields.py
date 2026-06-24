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
    empirical_segment_mfpt,
    estimate_binned_diffusion,
    load_gexf_segments,
    solve_mfpt,
    transition_pairs,
    colored_flux_mfpt_from_gexf,
    colored_flux_dataset_from_gexf,
)
from committor_calculator.reference import (
    build_reversible_grid_generator,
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


def solve_double_well_mfpt():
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
    state_a = BoxState.from_center(left, 0.2, name="A")
    state_b = BoxState.from_center(right, 0.2, name="B")
    reference_generator, reference_points, stationary, x_grid, y_grid = (
        build_reversible_grid_generator(
            double_potential,
            DOUBLE_DOMAIN,
            shape=(140, 140),
            diffusion=1.0,
            beta=DOUBLE_BETA,
        )
    )
    regularizer = basis.roughness_penalty(power=1)
    sol_to_a = solve_mfpt(
        model,
        basis,
        state_a,
        quadrature_points,
        quadrature_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=regularizer,
    )
    sol_to_b = solve_mfpt(
        model,
        basis,
        state_b,
        quadrature_points,
        quadrature_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        regularization_matrix=regularizer,
    )
    learned_to_a = sol_to_a.evaluate(basis, reference_points)
    learned_to_b = sol_to_b.evaluate(basis, reference_points)
    ref_to_a = solve_reference_mfpt(reference_generator, reference_points, state_a)
    ref_to_b = solve_reference_mfpt(reference_generator, reference_points, state_b)

    raw_b_to_a = weighted_state_average(
        learned_to_a, reference_points, stationary, state_b
    )
    raw_a_to_b = weighted_state_average(
        learned_to_b, reference_points, stationary, state_a
    )
    ref_b_to_a = weighted_state_average(ref_to_a, reference_points, stationary, state_b)
    ref_a_to_b = weighted_state_average(ref_to_b, reference_points, stationary, state_a)
    scale = 0.5 * (raw_b_to_a / ref_b_to_a + raw_a_to_b / ref_a_to_b)
    flux_dataset = colored_flux_dataset_from_gexf(
        PROJECT / "lineage_graph_merged.gexf",
        state_a,
        state_b,
        frame_interval=1.0,
    )
    flux_calibration = flux_dataset.result
    color_a = flux_dataset.colors == "A"
    color_b = flux_dataset.colors == "B"
    color_raw_a_to_b = _weighted_average(
        sol_to_b.evaluate(basis, flux_dataset.points[color_a]),
        flux_dataset.weights[color_a],
    )
    color_raw_b_to_a = _weighted_average(
        sol_to_a.evaluate(basis, flux_dataset.points[color_b]),
        flux_dataset.weights[color_b],
    )

    learned_to_a_scaled = learned_to_a / scale
    learned_to_b_scaled = learned_to_b / scale
    shape = x_grid.shape
    fields = {
        "T_A_ref": ref_to_a.reshape(shape),
        "T_A_raw": learned_to_a.reshape(shape),
        "T_A_scaled": learned_to_a_scaled.reshape(shape),
        "T_B_ref": ref_to_b.reshape(shape),
        "T_B_raw": learned_to_b.reshape(shape),
        "T_B_scaled": learned_to_b_scaled.reshape(shape),
    }
    summary = {
        "raw_mfpt_b_to_a": raw_b_to_a,
        "raw_mfpt_a_to_b": raw_a_to_b,
        "ref_mfpt_b_to_a": ref_b_to_a,
        "ref_mfpt_a_to_b": ref_a_to_b,
        "scale": scale,
        "scaled_mfpt_b_to_a": raw_b_to_a / scale,
        "scaled_mfpt_a_to_b": raw_a_to_b / scale,
        "rate_b_to_a_scaled": scale / raw_b_to_a,
        "rate_a_to_b_scaled": scale / raw_a_to_b,
        "colored_flux_mfpt_a_to_b": flux_calibration.mfpt_a_to_b,
        "colored_flux_mfpt_b_to_a": flux_calibration.mfpt_b_to_a,
        "colored_ensemble_raw_mfpt_a_to_b": color_raw_a_to_b,
        "colored_ensemble_raw_mfpt_b_to_a": color_raw_b_to_a,
        "colored_flux_scale_a_to_b": color_raw_a_to_b
        / flux_calibration.mfpt_a_to_b,
        "colored_flux_scale_b_to_a": color_raw_b_to_a
        / flux_calibration.mfpt_b_to_a,
        "colored_flux_events_a_to_b": flux_calibration.events_a_to_b,
        "colored_flux_events_b_to_a": flux_calibration.events_b_to_a,
        "colored_flux_effective_events_a_to_b": flux_calibration.effective_events_a_to_b,
        "colored_flux_effective_events_b_to_a": flux_calibration.effective_events_b_to_a,
    }
    plot_double_well(fields, x_grid, y_grid, state_a, state_b, summary)
    return summary


def plot_double_well(fields, x_grid, y_grid, state_a, state_b, summary):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    rows = [
        ("MFPT to A", "T_A_ref", "T_A_raw", "T_A_scaled", state_a),
        ("MFPT to B", "T_B_ref", "T_B_raw", "T_B_scaled", state_b),
    ]
    for row, (title, ref_key, raw_key, scaled_key, target) in enumerate(rows):
        vmax = np.nanpercentile(fields[ref_key], 98)
        for column, (key, label) in enumerate(
            [(ref_key, "reference"), (raw_key, "raw learned"), (scaled_key, "scaled learned")]
        ):
            im = axes[row, column].imshow(
                fields[key].T,
                origin="lower",
                extent=[
                    DOUBLE_DOMAIN[0, 0],
                    DOUBLE_DOMAIN[0, 1],
                    DOUBLE_DOMAIN[1, 0],
                    DOUBLE_DOMAIN[1, 1],
                ],
                cmap="magma",
                vmin=0,
                vmax=vmax,
                aspect="auto",
            )
            axes[row, column].set_title(f"{title}: {label}")
            axes[row, column].set_xlabel("x")
            axes[row, column].set_ylabel("y")
            lower = target.lower
            width, height = target.upper - target.lower
            axes[row, column].add_patch(
                plt.Rectangle(
                    lower,
                    width,
                    height,
                    fill=False,
                    edgecolor="white",
                    linewidth=1.5,
                )
            )
            fig.colorbar(im, ax=axes[row, column], shrink=0.86)
    fig.suptitle(
        "Muller-Brown/symmetric double well MFPT fields\n"
        f"global scale={summary['scale']:.3f}",
        fontsize=14,
        fontweight="bold",
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "double_well_mfpt_fields.png", dpi=180)
    plt.close(fig)


def state_weighted_average(values, points, weights, state):
    mask = state.contains(points)
    state_weights = weights[mask]
    state_weights = state_weights / state_weights.sum()
    return float(np.sum(state_weights * values[mask]))


def solve_alanine_mfpt():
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
    sol_to_a = solve_mfpt(
        model,
        basis,
        ALANINE_STATE_A,
        quadrature_points,
        quadrature_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=17,
    )
    sol_to_b = solve_mfpt(
        model,
        basis,
        ALANINE_STATE_B,
        quadrature_points,
        quadrature_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=17,
    )
    axis = np.linspace(-180.0, 180.0, 241)
    phi, psi = np.meshgrid(axis, axis, indexing="ij")
    grid = np.column_stack([phi.ravel(), psi.ravel()])
    t_to_a_grid = sol_to_a.evaluate(basis, grid).reshape(phi.shape)
    t_to_b_grid = sol_to_b.evaluate(basis, grid).reshape(phi.shape)
    t_to_a_pairs = sol_to_a.evaluate(basis, pairs.start)
    t_to_b_pairs = sol_to_b.evaluate(basis, pairs.start)
    mfpt_b_to_a = state_weighted_average(
        t_to_a_pairs, pairs.start, pairs.weights, ALANINE_STATE_B
    )
    mfpt_a_to_b = state_weighted_average(
        t_to_b_pairs, pairs.start, pairs.weights, ALANINE_STATE_A
    )

    empirical = {}
    for source, target, label in (
        (ALANINE_STATE_B, ALANINE_STATE_A, "empirical_b_to_a"),
        (ALANINE_STATE_A, ALANINE_STATE_B, "empirical_a_to_b"),
    ):
        try:
            value, hits, effective_hits = empirical_segment_mfpt(
                segments,
                source,
                target,
                frame_interval=1.0,
                require_source_entry=False,
            )
            empirical[label] = {
                "mfpt": value,
                "hits": hits,
                "effective_hits": effective_hits,
            }
        except ValueError as exc:
            empirical[label] = {"error": str(exc)}

    flux_dataset = colored_flux_dataset_from_gexf(
        PROJECT / "lineage_graph_merged_alanine_dipeptide.gexf",
        ALANINE_STATE_A,
        ALANINE_STATE_B,
        frame_interval=1.0,
        periods=ALANINE_PERIODS,
    )
    flux_calibration = flux_dataset.result
    color_a = flux_dataset.colors == "A"
    color_b = flux_dataset.colors == "B"
    color_raw_a_to_b = _weighted_average(
        sol_to_b.evaluate(basis, flux_dataset.points[color_a]),
        flux_dataset.weights[color_a],
    )
    color_raw_b_to_a = _weighted_average(
        sol_to_a.evaluate(basis, flux_dataset.points[color_b]),
        flux_dataset.weights[color_b],
    )

    calibration = {}
    scale = None
    if np.isfinite(flux_calibration.mfpt_b_to_a):
        scale = color_raw_b_to_a / flux_calibration.mfpt_b_to_a
        calibration = {
            "calibration_method": "B->A colored WE flux",
            "calibration_scale": scale,
            "box_scaled_mfpt_b_to_a_frames": mfpt_b_to_a / scale,
            "box_scaled_mfpt_a_to_b_frames": mfpt_a_to_b / scale,
            "colored_ensemble_scaled_mfpt_b_to_a_frames": color_raw_b_to_a / scale,
            "colored_ensemble_scaled_mfpt_a_to_b_frames": color_raw_a_to_b / scale,
            "box_scaled_rate_b_to_a_per_frame": scale / mfpt_b_to_a,
            "box_scaled_rate_a_to_b_per_frame": scale / mfpt_a_to_b,
        }
        if np.isfinite(flux_calibration.mfpt_a_to_b):
            calibration["heldout_a_to_b_colored_flux_mfpt_frames"] = (
                flux_calibration.mfpt_a_to_b
            )
            calibration["heldout_a_to_b_scaled_over_colored_flux"] = (
                color_raw_a_to_b / scale / flux_calibration.mfpt_a_to_b
            )

    summary = {
        "basis_order": [6, 6],
        "ridge": 1e-4,
        "raw_mfpt_b_to_a_frames": mfpt_b_to_a,
        "raw_mfpt_a_to_b_frames": mfpt_a_to_b,
        "raw_rate_b_to_a_per_frame": 1.0 / mfpt_b_to_a,
        "raw_rate_a_to_b_per_frame": 1.0 / mfpt_a_to_b,
        "boundary_rmse_to_a": sol_to_a.boundary_rmse,
        "boundary_rmse_to_b": sol_to_b.boundary_rmse,
        "colored_flux_mfpt_a_to_b": flux_calibration.mfpt_a_to_b,
        "colored_flux_mfpt_b_to_a": flux_calibration.mfpt_b_to_a,
        "colored_ensemble_raw_mfpt_a_to_b": color_raw_a_to_b,
        "colored_ensemble_raw_mfpt_b_to_a": color_raw_b_to_a,
        "colored_flux_scale_a_to_b": color_raw_a_to_b
        / flux_calibration.mfpt_a_to_b,
        "colored_flux_scale_b_to_a": color_raw_b_to_a
        / flux_calibration.mfpt_b_to_a,
        "colored_flux_events_a_to_b": flux_calibration.events_a_to_b,
        "colored_flux_events_b_to_a": flux_calibration.events_b_to_a,
        "colored_flux_effective_events_a_to_b": flux_calibration.effective_events_a_to_b,
        "colored_flux_effective_events_b_to_a": flux_calibration.effective_events_b_to_a,
        **calibration,
        **empirical,
    }
    plot_alanine(phi, psi, t_to_a_grid, t_to_b_grid, summary)
    return summary


def plot_alanine(phi, psi, t_to_a, t_to_b, summary):
    scale = summary.get("calibration_scale")
    if scale is None:
        panels = [
            (t_to_a, "raw MFPT to C7eq", ALANINE_STATE_A),
            (t_to_b, "raw MFPT to C7ax", ALANINE_STATE_B),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        axes = axes.ravel()
    else:
        panels = [
            (t_to_a, "raw MFPT to C7eq", ALANINE_STATE_A),
            (t_to_b, "raw MFPT to C7ax", ALANINE_STATE_B),
            (t_to_a / scale, "scaled MFPT to C7eq", ALANINE_STATE_A),
            (t_to_b / scale, "scaled MFPT to C7ax", ALANINE_STATE_B),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        axes = axes.ravel()
    for ax, field, title, state in (
        (axis, field, title, state)
        for axis, (field, title, state) in zip(axes, panels)
    ):
        finite = np.isfinite(field)
        vmax = np.nanpercentile(field[finite], 97)
        im = ax.imshow(
            np.clip(field.T, 0.0, vmax),
            origin="lower",
            extent=[-180, 180, -180, 180],
            cmap="magma",
            vmin=0,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("phi")
        ax.set_ylabel("psi")
        theta = np.linspace(0.0, 2.0 * np.pi, 240)
        curve = state.center + np.column_stack(
            [state.radii[0] * np.cos(theta), state.radii[1] * np.sin(theta)]
        )
        curve = (curve + 180.0) % 360.0 - 180.0
        jumps = np.any(np.abs(np.diff(curve, axis=0)) > 120.0, axis=1)
        start = 0
        for jump in np.flatnonzero(jumps):
            if jump + 1 - start > 1:
                ax.plot(
                    curve[start : jump + 1, 0],
                    curve[start : jump + 1, 1],
                    color="white",
                    linewidth=1.2,
                )
            start = jump + 1
        if curve.shape[0] - start > 1:
            ax.plot(
                curve[start:, 0],
                curve[start:, 1],
                color="white",
                linewidth=1.2,
            )
        fig.colorbar(im, ax=ax, shrink=0.86)
    if scale is None:
        title = "Alanine dipeptide raw variational MFPT fields\nuncalibrated frame units"
    else:
        title = (
            "Alanine dipeptide variational MFPT fields\n"
            f"bottom row scaled by B->A colored-flux scale={scale:.3f}"
        )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "alanine_mfpt_fields.png", dpi=180)
    plt.close(fig)


def _weighted_average(values, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sum(weights * np.asarray(values, dtype=float)))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "double_well": solve_double_well_mfpt(),
        "alanine": solve_alanine_mfpt(),
    }
    output = RESULTS / "mfpt_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
