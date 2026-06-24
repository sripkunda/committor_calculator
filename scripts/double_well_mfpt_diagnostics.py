from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

from committor_calculator import (
    BoxState,
    CosineTensorBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    first_passage_samples,
    kaplan_meier_restricted_mean,
    load_gexf_segments,
    solve_mfpt,
    transition_pairs,
)
from committor_calculator.reference import (
    build_reversible_grid_generator,
    solve_reference_mfpt,
    weighted_state_average,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PACKAGE_ROOT / "results"
DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
BETA = 1.1


def potential(x, y):
    return (
        3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
        - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
        - 5 * np.exp(-(x - 1) ** 2 - y**2)
        - 5 * np.exp(-(x + 1) ** 2 - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


def grad_potential(x, y):
    g1 = 3 * np.exp(-x**2 - (y - 1 / 3) ** 2)
    g2 = -3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
    g3 = -5 * np.exp(-(x - 1) ** 2 - y**2)
    g4 = -5 * np.exp(-(x + 1) ** 2 - y**2)
    d_x = (
        g1 * (-2 * x)
        + g2 * (-2 * x)
        + g3 * (-2 * (x - 1))
        + g4 * (-2 * (x + 1))
        + 0.8 * x**3
    )
    d_y = (
        g1 * (-2 * (y - 1 / 3))
        + g2 * (-2 * (y - 5 / 3))
        + g3 * (-2 * y)
        + g4 * (-2 * y)
        + 0.8 * (y - 1 / 3) ** 3
    )
    return d_x, d_y


def weighted_average(values, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sum(weights * np.asarray(values, dtype=float)))


def grid_generator_from_diffusion(diffusion_field, shape=(120, 105), scale=1.0):
    x = np.linspace(DOMAIN[0, 0], DOMAIN[0, 1], shape[0])
    y = np.linspace(DOMAIN[1, 0], DOMAIN[1, 1], shape[1])
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    x_grid, y_grid = np.meshgrid(x, y, indexing="ij")
    points = np.column_stack([x_grid.ravel(), y_grid.ravel()])
    tensors = diffusion_field.evaluate(points).reshape(shape + (2, 2)) * scale
    energy = potential(x_grid, y_grid)
    size = shape[0] * shape[1]
    rows = []
    columns = []
    values = []
    diagonal = np.zeros(size)

    def flat(i, j):
        return i * shape[1] + j

    def add_edge(i0, j0, i1, j1, conductance):
        first = flat(i0, j0)
        second = flat(i1, j1)
        delta = energy[i1, j1] - energy[i0, j0]
        forward = conductance * np.exp(-0.5 * BETA * delta)
        backward = conductance * np.exp(0.5 * BETA * delta)
        rows.extend([first, second])
        columns.extend([second, first])
        values.extend([forward, backward])
        diagonal[first] -= forward
        diagonal[second] -= backward

    for i in range(shape[0] - 1):
        for j in range(shape[1]):
            a_face = 0.5 * (tensors[i, j, 0, 0] + tensors[i + 1, j, 0, 0])
            add_edge(i, j, i + 1, j, 0.5 * a_face / dx**2)
    for i in range(shape[0]):
        for j in range(shape[1] - 1):
            a_face = 0.5 * (tensors[i, j, 1, 1] + tensors[i, j + 1, 1, 1])
            add_edge(i, j, i, j + 1, 0.5 * a_face / dy**2)

    indices = np.arange(size)
    rows.extend(indices)
    columns.extend(indices)
    values.extend(diagonal)
    generator = sp.coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    stationary = np.exp(-BETA * (energy.ravel() - energy.min()))
    stationary /= stationary.sum()
    return generator, points, stationary, x_grid, y_grid


def solve_grid_mfpt(generator, points, target):
    matrix = generator.tolil(copy=True)
    rhs = -np.ones(points.shape[0])
    boundary = np.flatnonzero(target.contains(points))
    matrix[boundary, :] = 0.0
    matrix[boundary, boundary] = 1.0
    rhs[boundary] = 0.0
    return spsolve(matrix.tocsr(), rhs)


def generator_residual_on_grid(solution, basis, grid_points, target):
    values = solution.evaluate(basis, grid_points)
    x = np.unique(grid_points[:, 0])
    y = np.unique(grid_points[:, 1])
    shape = (x.size, y.size)
    field = values.reshape(shape)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    d_x = np.gradient(field, dx, axis=0, edge_order=2)
    d_y = np.gradient(field, dy, axis=1, edge_order=2)
    d_xx = np.gradient(d_x, dx, axis=0, edge_order=2)
    d_yy = np.gradient(d_y, dy, axis=1, edge_order=2)
    gx, gy = grad_potential(*np.meshgrid(x, y, indexing="ij"))
    residual = -gx * d_x - gy * d_y + d_xx + d_yy + 1.0
    residual[target.contains(grid_points).reshape(shape)] = np.nan
    return field, residual


def calibration_probe(label, segments, model, basis, source, target, q_points, q_weights):
    samples = first_passage_samples(segments, source, target, 1.0, require_source_entry=True)
    km = kaplan_meier_restricted_mean(samples)
    solution = solve_mfpt(
        model,
        basis,
        target,
        q_points,
        q_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=15,
        regularization_matrix=basis.roughness_penalty(power=1),
    )
    raw = weighted_average(solution.evaluate(basis, samples.entry_points), samples.weights)
    return {
        "label": label,
        "entries": int(samples.durations.size),
        "observed_fraction": km.observed_fraction,
        "km_restricted_mean": km.restricted_mean,
        "km_tail_survival": km.tail_survival,
        "variational_raw": raw,
        "scale": raw / km.restricted_mean,
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged.gexf",
        PACKAGE_ROOT / "cache" / "double_well_segments.npz",
    )
    pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
    pairs = pairs.weighted_resample(320_000, seed=17)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=1.0,
        bins=(56, 49),
        domain=DOMAIN,
        smooth_sigma=0.75,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=160_000, seed=31)
    basis = CosineTensorBasis(DOMAIN, (10, 8))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)
    left = minimize(lambda z: potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: potential(z[0], z[1]), [1.0, 0.0]).x
    state_a = BoxState.from_center(left, 0.2, name="A")
    state_b = BoxState.from_center(right, 0.2, name="B")

    reg = basis.roughness_penalty(power=1)
    t_to_a = solve_mfpt(model, basis, state_a, q_points, q_weights, ridge=1e-4, boundary_penalty=1e5, regularization_matrix=reg)
    t_to_b = solve_mfpt(model, basis, state_b, q_points, q_weights, ridge=1e-4, boundary_penalty=1e5, regularization_matrix=reg)

    ref_gen, ref_points, ref_pi, ref_x, ref_y = build_reversible_grid_generator(
        potential, DOMAIN, shape=(140, 140), diffusion=1.0, beta=BETA
    )
    ref_to_a = solve_reference_mfpt(ref_gen, ref_points, state_a)
    ref_to_b = solve_reference_mfpt(ref_gen, ref_points, state_b)
    raw_to_a = t_to_a.evaluate(basis, ref_points)
    raw_to_b = t_to_b.evaluate(basis, ref_points)
    raw_b_to_a = weighted_state_average(raw_to_a, ref_points, ref_pi, state_b)
    raw_a_to_b = weighted_state_average(raw_to_b, ref_points, ref_pi, state_a)
    ref_b_to_a = weighted_state_average(ref_to_a, ref_points, ref_pi, state_b)
    ref_a_to_b = weighted_state_average(ref_to_b, ref_points, ref_pi, state_a)
    scale = 0.5 * (raw_b_to_a / ref_b_to_a + raw_a_to_b / ref_a_to_b)

    learned_gen, learned_points, learned_pi, learned_x, learned_y = grid_generator_from_diffusion(
        diffusion, shape=(120, 105), scale=1.0
    )
    learned_grid_to_a = solve_grid_mfpt(learned_gen, learned_points, state_a)
    learned_grid_to_b = solve_grid_mfpt(learned_gen, learned_points, state_b)
    learned_grid_b_to_a = weighted_state_average(
        learned_grid_to_a, learned_points, learned_pi, state_b
    )
    learned_grid_a_to_b = weighted_state_average(
        learned_grid_to_b, learned_points, learned_pi, state_a
    )

    channel_sources = [
        (
            "left shoulder to saddle",
            BoxState.from_center([-0.65, 0.0], 0.25, name="source"),
            BoxState.from_center([0.0, 0.45], 0.25, name="target"),
        ),
        (
            "saddle to right shoulder",
            BoxState.from_center([0.0, 0.45], 0.25, name="source"),
            BoxState.from_center([0.65, 0.0], 0.25, name="target"),
        ),
        (
            "left shoulder to right shoulder",
            BoxState.from_center([-0.65, 0.0], 0.25, name="source"),
            BoxState.from_center([0.65, 0.0], 0.25, name="target"),
        ),
    ]
    channel_calibration = [
        calibration_probe(label, segments, model, basis, source, target, q_points, q_weights)
        for label, source, target in channel_sources
    ]

    field_a, residual_a = generator_residual_on_grid(t_to_a, basis, ref_points, state_a)
    field_b, residual_b = generator_residual_on_grid(t_to_b, basis, ref_points, state_b)
    plot_diagnostics(
        ref_x,
        ref_y,
        field_a,
        field_b,
        raw_to_a.reshape(ref_x.shape) / scale,
        raw_to_b.reshape(ref_x.shape) / scale,
        ref_to_a.reshape(ref_x.shape),
        ref_to_b.reshape(ref_x.shape),
        residual_a,
        residual_b,
    )

    output = {
        "box_mfpt": {
            "raw_b_to_a": raw_b_to_a,
            "raw_a_to_b": raw_a_to_b,
            "reference_b_to_a": ref_b_to_a,
            "reference_a_to_b": ref_a_to_b,
            "scale": scale,
            "scaled_b_to_a": raw_b_to_a / scale,
            "scaled_a_to_b": raw_a_to_b / scale,
        },
        "grid_solve_same_diffusion": {
            "raw_b_to_a": learned_grid_b_to_a,
            "raw_a_to_b": learned_grid_a_to_b,
            "scale_to_reference_b_to_a": learned_grid_b_to_a / ref_b_to_a,
            "scale_to_reference_a_to_b": learned_grid_a_to_b / ref_a_to_b,
        },
        "channel_calibration": channel_calibration,
        "residual": {
            "to_a_abs_median": float(np.nanmedian(np.abs(residual_a))),
            "to_a_abs_p95": float(np.nanpercentile(np.abs(residual_a), 95)),
            "to_b_abs_median": float(np.nanmedian(np.abs(residual_b))),
            "to_b_abs_p95": float(np.nanpercentile(np.abs(residual_b), 95)),
        },
    }
    (RESULTS / "double_well_mfpt_diagnostics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, indent=2))


def plot_diagnostics(x_grid, y_grid, raw_a, raw_b, scaled_a, scaled_b, ref_a, ref_b, res_a, res_b):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
    panels = [
        (ref_a, "reference T_A", "magma"),
        (scaled_a, "scaled cosine T_A", "magma"),
        (scaled_a - ref_a, "scaled error T_A", "coolwarm"),
        (res_a, "raw residual L T_A + 1", "coolwarm"),
        (ref_b, "reference T_B", "magma"),
        (scaled_b, "scaled cosine T_B", "magma"),
        (scaled_b - ref_b, "scaled error T_B", "coolwarm"),
        (res_b, "raw residual L T_B + 1", "coolwarm"),
    ]
    extent = [DOMAIN[0, 0], DOMAIN[0, 1], DOMAIN[1, 0], DOMAIN[1, 1]]
    for ax, (field, title, cmap) in zip(axes.ravel(), panels):
        if "error" in title or "residual" in title:
            vmax = np.nanpercentile(np.abs(field), 97)
            vmin = -vmax
        else:
            vmin = 0.0
            vmax = np.nanpercentile(field, 98)
        im = ax.imshow(field.T, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle("Double-well MFPT diagnostics", fontsize=15, fontweight="bold")
    fig.savefig(RESULTS / "double_well_mfpt_diagnostics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
