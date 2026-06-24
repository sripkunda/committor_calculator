from __future__ import annotations

import json
from dataclasses import dataclass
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
    solve_mfpt,
    transition_pairs,
)
from committor_calculator.diagnostics import weighted_correlation, weighted_rmse
from committor_calculator.diffusion import DiffusionField
from committor_calculator.reference import (
    build_reversible_grid_generator,
    solve_reference_committor,
    solve_reference_mfpt,
    weighted_state_average,
)


PROJECT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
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


@dataclass(frozen=True)
class ConstantDiffusion:
    tensor: np.ndarray

    def evaluate(self, points):
        points = np.asarray(points)
        return np.broadcast_to(self.tensor, (points.shape[0], 2, 2)).copy()


def weighted_global_tensor(pairs, frame_interval):
    pairs = pairs.normalized()
    increments = pairs.stop - pairs.start
    weights = pairs.weights / pairs.weights.sum()
    tensor = np.einsum("n,ni,nj->ij", weights, increments, increments)
    return tensor / frame_interval


def diffusion_summary(field, points):
    tensors = field.evaluate(points)
    eigvals = np.linalg.eigvalsh(tensors)
    mean_tensor = tensors.mean(axis=0)
    mean_eigs = np.linalg.eigvalsh(mean_tensor)
    return {
        "mean_tensor": mean_tensor.tolist(),
        "mean_eigs": mean_eigs.tolist(),
        "min_eig_p01": float(np.quantile(eigvals[:, 0], 0.01)),
        "max_eig_p99": float(np.quantile(eigvals[:, 1], 0.99)),
        "anisotropy_median": float(
            np.median(eigvals[:, 1] / np.maximum(eigvals[:, 0], 1e-15))
        ),
    }


def evaluate_method(
    label,
    diffusion,
    pairs,
    reference_generator,
    reference_points,
    stationary,
    left,
    right,
    orders=(10, 8),
    side=0.2,
    ridge=1e-4,
):
    basis = CosineTensorBasis(DOMAIN, orders)
    quadrature_points, quadrature_weights = empirical_quadrature(
        pairs, size=160_000, seed=31
    )
    model = build_dirichlet_model(
        quadrature_points, quadrature_weights, basis, diffusion
    )
    state_a = BoxState.from_center(left, side, name="A")
    state_b = BoxState.from_center(right, side, name="B")
    committor = solve_committor(
        model,
        basis,
        state_a,
        state_b,
        ridge=ridge,
        boundary_penalty=1e5,
        regularization_matrix=basis.roughness_penalty(power=1),
    )
    reference_q = solve_reference_committor(
        reference_generator, reference_points, state_a, state_b
    )
    learned_q_raw = committor.evaluate(basis, reference_points)
    learned_q = np.clip(learned_q_raw, 0.0, 1.0)

    t_to_a = solve_mfpt(
        model,
        basis,
        state_a,
        quadrature_points,
        quadrature_weights,
        ridge=ridge,
        boundary_penalty=1e5,
        regularization_matrix=basis.roughness_penalty(power=1),
    )
    t_to_b = solve_mfpt(
        model,
        basis,
        state_b,
        quadrature_points,
        quadrature_weights,
        ridge=ridge,
        boundary_penalty=1e5,
        regularization_matrix=basis.roughness_penalty(power=1),
    )
    ref_t_to_a = solve_reference_mfpt(
        reference_generator, reference_points, state_a
    )
    ref_t_to_b = solve_reference_mfpt(
        reference_generator, reference_points, state_b
    )
    learned_t_to_a = t_to_a.evaluate(basis, reference_points)
    learned_t_to_b = t_to_b.evaluate(basis, reference_points)
    raw_b_to_a = weighted_state_average(
        learned_t_to_a, reference_points, stationary, state_b
    )
    raw_a_to_b = weighted_state_average(
        learned_t_to_b, reference_points, stationary, state_a
    )
    ref_b_to_a = weighted_state_average(
        ref_t_to_a, reference_points, stationary, state_b
    )
    ref_a_to_b = weighted_state_average(
        ref_t_to_b, reference_points, stationary, state_a
    )

    scale_b_to_a = raw_b_to_a / ref_b_to_a
    scale_a_to_b = raw_a_to_b / ref_a_to_b
    scale = 0.5 * (scale_b_to_a + scale_a_to_b)
    return {
        "label": label,
        "orders": orders,
        "side": side,
        "ridge": ridge,
        "q_rmse": weighted_rmse(learned_q, reference_q, stationary),
        "q_corr": weighted_correlation(learned_q, reference_q, stationary),
        "q_raw_min": float(learned_q_raw.min()),
        "q_raw_max": float(learned_q_raw.max()),
        "q_boundary_rmse": committor.boundary_rmse,
        "raw_mfpt_b_to_a": raw_b_to_a,
        "raw_mfpt_a_to_b": raw_a_to_b,
        "ref_mfpt_b_to_a": ref_b_to_a,
        "ref_mfpt_a_to_b": ref_a_to_b,
        "scale_b_to_a": scale_b_to_a,
        "scale_a_to_b": scale_a_to_b,
        "scale_mean": scale,
        "scaled_mfpt_b_to_a": raw_b_to_a / scale,
        "scaled_mfpt_a_to_b": raw_a_to_b / scale,
    }


def main():
    segments = load_gexf_segments(
        PROJECT / "lineage_graph_merged.gexf",
        PACKAGE_ROOT / "cache" / "double_well_segments.npz",
    )
    left = minimize(lambda z: potential(z[0], z[1]), [-1.0, 0.0]).x
    right = minimize(lambda z: potential(z[0], z[1]), [1.0, 0.0]).x
    reference_generator, reference_points, stationary, _, _ = (
        build_reversible_grid_generator(
            potential, DOMAIN, shape=(140, 140), diffusion=1.0, beta=BETA
        )
    )

    output = []
    for lag_steps in (1, 2, 4):
        pairs = transition_pairs(segments, lag_steps=lag_steps, domain=DOMAIN)
        pairs = pairs.weighted_resample(320_000, seed=17)
        frame_interval = float(lag_steps)
        global_tensor = weighted_global_tensor(pairs, frame_interval)
        isotropic = np.eye(2) * np.trace(global_tensor) / 2.0
        methods = [
            ("constant_full", ConstantDiffusion(global_tensor)),
            ("constant_isotropic", ConstantDiffusion(isotropic)),
        ]
        for smooth_sigma in (0.75, 1.5, 2.5, 4.0):
            field = estimate_binned_diffusion(
                pairs,
                frame_interval=frame_interval,
                bins=(56, 49),
                domain=DOMAIN,
                smooth_sigma=smooth_sigma,
            )
            methods.append((f"binned_sigma_{smooth_sigma}", field))
        for label, diffusion in methods:
            result = evaluate_method(
                f"lag_{lag_steps}_{label}",
                diffusion,
                pairs,
                reference_generator,
                reference_points,
                stationary,
                left,
                right,
            )
            result["lag_steps"] = lag_steps
            result["frame_interval"] = frame_interval
            result["diffusion"] = diffusion_summary(
                diffusion, reference_points[::20]
            )
            output.append(result)
            print(json.dumps(result), flush=True)

    exact_pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
    exact_pairs = exact_pairs.weighted_resample(320_000, seed=17)
    for label, diffusion in (
        ("exact_reference_a_2_with_we_measure", ConstantDiffusion(2.0 * np.eye(2))),
        ("exact_reference_a_1_with_we_measure", ConstantDiffusion(np.eye(2))),
    ):
        result = evaluate_method(
            label,
            diffusion,
            exact_pairs,
            reference_generator,
            reference_points,
            stationary,
            left,
            right,
        )
        result["lag_steps"] = None
        result["frame_interval"] = None
        result["diffusion"] = diffusion_summary(diffusion, reference_points[::20])
        output.append(result)
        print(json.dumps(result), flush=True)

    result_file = PACKAGE_ROOT / "results" / "double_well_diffusion_debug.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
