from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor_kmc import (
    BoxState,
    CosineTensorBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    hill_scale_for_pair,
    load_lineage_dat_segments,
    solve_committor,
    solve_mfpt,
    transition_pairs,
)
from committor_kmc.diagnostics import weighted_correlation, weighted_rmse
from committor_kmc.reference import (
    build_reversible_grid_generator,
    solve_reference_committor,
    solve_reference_mfpt,
    weighted_state_average,
)


PROJECT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PACKAGE_ROOT / "results" / "mb_three_state_variational"

DOMAIN = np.array([[-2.0, 2.0], [-1.5, 2.5]])
BETA_REFERENCE = 1.1
FRAME_INTERVAL = 1.0
LABELS = ["A", "B", "C"]


def potential(x, y):
    return (
        3 * np.exp(-(x**2) - (y - 1 / 3) ** 2)
        - 3 * np.exp(-(x**2) - (y - 5 / 3) ** 2)
        - 5 * np.exp(-((x - 1) ** 2) - y**2)
        - 5 * np.exp(-((x + 1) ** 2) - y**2)
        + 0.2 * x**4
        + 0.2 * (y - 1 / 3) ** 4
    )


@dataclass(frozen=True)
class UnionState:
    states: tuple
    name: str = "union"

    def contains(self, points):
        mask = np.zeros(np.asarray(points).shape[0], dtype=bool)
        for state in self.states:
            mask |= state.contains(points)
        return mask

    def collocation_points(self, resolution=11):
        return np.vstack(
            [state.collocation_points(resolution) for state in self.states]
        )


def states():
    return {
        "A": BoxState(np.array([-1.2, -0.2]), np.array([-0.8, 0.2]), name="A"),
        "B": BoxState(np.array([-0.1, 1.4]), np.array([0.1, 1.6]), name="B"),
        "C": BoxState(np.array([0.8, -0.2]), np.array([1.2, 0.2]), name="C"),
    }


def state_average(values, points, weights, state):
    mask = state.contains(points)
    local = weights[mask]
    local = local / local.sum()
    return float(np.sum(local * np.asarray(values)[mask]))


def stationary_from_K(K):
    n = K.shape[0]
    lhs = np.vstack([K.T, np.ones(n)])
    rhs = np.zeros(n + 1)
    rhs[-1] = 1.0
    pi, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    return pi


def build_rate_matrix(rate_results, scale=1.0):
    K = np.zeros((len(LABELS), len(LABELS)))
    for i, source in enumerate(LABELS):
        for j, target in enumerate(LABELS):
            if i == j:
                continue
            K[i, j] = scale * rate_results[source]["raw_rates"][target]
        K[i, i] = -K[i].sum()
    return K, stationary_from_K(K)


def solve_reference_rate_decomposition(ref_gen, ref_points, ref_pi, state_map):
    results = {}
    q_fields = {}
    t_fields = {}
    for source in LABELS:
        others = [label for label in LABELS if label != source]
        first, second = others
        source_state = state_map[source]
        target_union = UnionState(
            (state_map[first], state_map[second]),
            name=f"{first}_or_{second}",
        )
        mfpt = solve_reference_mfpt(ref_gen, ref_points, target_union)
        tau = weighted_state_average(mfpt, ref_points, ref_pi, source_state)
        q_first = solve_reference_committor(
            ref_gen, ref_points, state_map[second], state_map[first]
        )
        p_first = weighted_state_average(q_first, ref_points, ref_pi, source_state)
        p_first = float(np.clip(p_first, 0.0, 1.0))
        branches = {first: p_first, second: 1.0 - p_first}
        raw_rates = {label: 0.0 for label in LABELS}
        for target in others:
            raw_rates[target] = branches[target] / tau
        results[source] = {
            "tau_escape": float(tau),
            "branching": branches,
            "raw_rates": raw_rates,
        }
        t_fields[source] = mfpt
        q_fields[f"{source}_branch_to_{first}"] = q_first
    return results, q_fields, t_fields


def solve_learned_rate_decomposition(model, basis, q_points, q_weights, state_map):
    regularizer = basis.roughness_penalty(power=1)
    results = {}
    q_fields = {}
    t_fields = {}
    for source in LABELS:
        others = [label for label in LABELS if label != source]
        first, second = others
        source_state = state_map[source]
        target_union = UnionState(
            (state_map[first], state_map[second]),
            name=f"{first}_or_{second}",
        )
        mfpt_solution = solve_mfpt(
            model,
            basis,
            target_union,
            q_points,
            q_weights,
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
            regularization_matrix=regularizer,
        )
        q_solution = solve_committor(
            model,
            basis,
            state_map[second],
            state_map[first],
            ridge=1e-4,
            boundary_penalty=1e5,
            boundary_resolution=17,
            regularization_matrix=regularizer,
        )
        tau = state_average(
            mfpt_solution.evaluate(basis, q_points),
            q_points,
            q_weights,
            source_state,
        )
        p_first = state_average(
            np.clip(q_solution.evaluate(basis, q_points), 0.0, 1.0),
            q_points,
            q_weights,
            source_state,
        )
        p_first = float(np.clip(p_first, 0.0, 1.0))
        branches = {first: p_first, second: 1.0 - p_first}
        raw_rates = {label: 0.0 for label in LABELS}
        for target in others:
            raw_rates[target] = branches[target] / tau
        results[source] = {
            "tau_escape": float(tau),
            "branching": branches,
            "raw_rates": raw_rates,
            "mfpt_boundary_rmse": mfpt_solution.boundary_rmse,
            "committor_boundary_rmse": q_solution.boundary_rmse,
        }
        t_fields[source] = mfpt_solution
        q_fields[f"{source}_branch_to_{first}"] = q_solution
    return results, q_fields, t_fields


def compute_hill_scale(segments, model, basis, q_points, q_weights):
    regularizer = basis.roughness_penalty(power=1)
    source = BoxState.from_center([0.0, 0.45], 0.30, "saddle_source")
    target = BoxState.from_center([0.65, 0.0], 0.30, "right_shoulder")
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
    return hill_scale_for_pair(
        "saddle to right shoulder",
        segments,
        source,
        target,
        lambda points: q_solution.evaluate(basis, points),
        lambda points: t_solution.evaluate(basis, points),
        frame_interval=FRAME_INTERVAL,
    )


def plot_committor_comparisons(
    ref_x,
    ref_y,
    ref_points,
    ref_pi,
    state_map,
    learned_q_fields,
    reference_q_fields,
    basis,
):
    extent = [DOMAIN[0, 0], DOMAIN[0, 1], DOMAIN[1, 0], DOMAIN[1, 1]]
    requested = [
        ("A -> B branching", "A_branch_to_B"),
        ("A -> C branching", "A_branch_to_B"),
    ]
    metrics = {}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, (title, key) in enumerate(requested):
        learned = np.clip(learned_q_fields[key].evaluate(basis, ref_points), 0.0, 1.0)
        reference = reference_q_fields[key]
        if "C" in title:
            learned = 1.0 - learned
            reference = 1.0 - reference
        corr = weighted_correlation(learned, reference, ref_pi)
        rmse = weighted_rmse(learned, reference, ref_pi)
        metrics[title] = {"correlation": float(corr), "rmse": float(rmse)}
        panels = [
            (reference.reshape(ref_x.shape), f"reference {title}", "RdBu_r", 0.0, 1.0),
            (
                learned.reshape(ref_x.shape),
                f"learned {title}\ncorr={corr:.4f}, RMSE={rmse:.4f}",
                "RdBu_r",
                0.0,
                1.0,
            ),
            (
                (learned - reference).reshape(ref_x.shape),
                "learned - reference",
                "coolwarm",
                -0.25,
                0.25,
            ),
        ]
        for ax, (field, label, cmap, vmin, vmax) in zip(axes[row], panels):
            im = ax.imshow(
                field.T,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            for state in state_map.values():
                width, height = state.upper - state.lower
                ax.add_patch(
                    plt.Rectangle(
                        state.lower,
                        width,
                        height,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.2,
                    )
                )
            ax.set_title(label)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle("Muller-Brown 3-state branching committors from A")
    out = RESULTS / "committor_A_to_B_A_to_C_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return metrics


def plot_rate_matrix(K_learned, K_reference):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    matrices = [
        (K_reference, "reference K", "viridis"),
        (K_learned, "learned Hill-calibrated K", "viridis"),
        (K_learned - K_reference, "learned - reference", "coolwarm"),
    ]
    vmax = max(np.max(np.abs(K_reference)), np.max(np.abs(K_learned)))
    err = max(np.max(np.abs(K_learned - K_reference)), 1e-12)
    for ax, (matrix, title, cmap) in zip(axes, matrices):
        if "difference" in title or "learned -" in title:
            im = ax.imshow(matrix, cmap=cmap, vmin=-err, vmax=err)
        else:
            im = ax.imshow(matrix, cmap=cmap, vmin=-vmax, vmax=vmax)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.4f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("to")
        ax.set_ylabel("from")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.savefig(RESULTS / "rate_matrix_comparison.png", dpi=180)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    cache_dir = PACKAGE_ROOT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_dir = PROJECT / "inputs" / "DW" / "we"
    data_paths = [data_dir / f"lineage_{index}.dat" for index in range(4)]
    state_map = states()

    segments = load_lineage_dat_segments(
        data_paths,
        cache_path=cache_dir / "mb_three_state_segments.npz",
        beta=1.0,
    )
    pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
    pairs = pairs.weighted_resample(420_000, seed=17)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=FRAME_INTERVAL,
        bins=(64, 64),
        domain=DOMAIN,
        smooth_sigma=0.8,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=220_000, seed=31)
    basis = CosineTensorBasis(DOMAIN, (12, 10))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)

    ref_gen, ref_points, ref_pi, ref_x, ref_y = build_reversible_grid_generator(
        potential,
        DOMAIN,
        shape=(150, 150),
        diffusion=1.0,
        beta=BETA_REFERENCE,
    )
    learned_rates, learned_q_fields, learned_t_fields = solve_learned_rate_decomposition(
        model, basis, q_points, q_weights, state_map
    )
    reference_rates, reference_q_fields, reference_t_fields = (
        solve_reference_rate_decomposition(ref_gen, ref_points, ref_pi, state_map)
    )

    K_raw, pi_raw = build_rate_matrix(learned_rates, scale=1.0)
    K_ref, pi_ref = build_rate_matrix(reference_rates, scale=1.0)
    reference_scales = []
    for source in LABELS:
        learned_tau = learned_rates[source]["tau_escape"]
        reference_tau = reference_rates[source]["tau_escape"]
        reference_scales.append(learned_tau / reference_tau)
    reference_clock_scale = float(np.median(reference_scales))
    hill = compute_hill_scale(segments, model, basis, q_points, q_weights)
    hill_clock_scale = float(hill.get("scale", reference_clock_scale))
    K_hill, pi_hill = build_rate_matrix(learned_rates, scale=hill_clock_scale)

    committor_metrics = plot_committor_comparisons(
        ref_x,
        ref_y,
        ref_points,
        ref_pi,
        state_map,
        learned_q_fields,
        reference_q_fields,
        basis,
    )
    plot_rate_matrix(K_hill, K_ref)

    summary = {
        "domain": DOMAIN.tolist(),
        "beta_reference": BETA_REFERENCE,
        "basis": {"type": "CosineTensorBasis", "orders": [12, 10]},
        "states": {
            label: {
                "lower": state_map[label].lower.tolist(),
                "upper": state_map[label].upper.tolist(),
            }
            for label in LABELS
        },
        "clock_calibration": {
            "hill_pair": hill,
            "hill_clock_scale": hill_clock_scale,
            "reference_clock_scale_median": reference_clock_scale,
            "reference_clock_scales_by_source": dict(zip(LABELS, reference_scales)),
        },
        "learned_raw": learned_rates,
        "reference": reference_rates,
        "committor_metrics": committor_metrics,
        "K_raw": K_raw.tolist(),
        "pi_raw": pi_raw.tolist(),
        "K_hill_calibrated": K_hill.tolist(),
        "pi_hill_calibrated": pi_hill.tolist(),
        "K_reference": K_ref.tolist(),
        "pi_reference": pi_ref.tolist(),
        "requested_rates": {
            "A_to_B_raw": learned_rates["A"]["raw_rates"]["B"],
            "A_to_C_raw": learned_rates["A"]["raw_rates"]["C"],
            "A_to_B_hill_calibrated": K_hill[0, 1],
            "A_to_C_hill_calibrated": K_hill[0, 2],
            "A_to_B_reference": K_ref[0, 1],
            "A_to_C_reference": K_ref[0, 2],
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.save(RESULTS / "K_raw.npy", K_raw)
    np.save(RESULTS / "K_hill_calibrated.npy", K_hill)
    np.save(RESULTS / "K_reference.npy", K_ref)
    np.save(RESULTS / "pi_hill_calibrated.npy", pi_hill)
    np.save(RESULTS / "labels.npy", np.asarray(LABELS))

    print(json.dumps(summary, indent=2))
    print(f"Rate outputs written to {RESULTS}")


if __name__ == "__main__":
    main()
