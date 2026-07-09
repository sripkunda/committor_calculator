from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor_kmc import (
    BoxState,
    EllipseState,
    evaluate_hill_rate,
    PeriodicFourierBasis,
    build_dirichlet_model,
    empirical_quadrature,
    estimate_binned_diffusion,
    load_lineage_dat_segments,
    solve_committor,
    solve_mfpt,
    transition_pairs,
)


PROJECT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PACKAGE_ROOT / "results"
DOMAIN = np.array([[-180.0, 180.0], [-180.0, 180.0]])
PERIODS = np.array([360.0, 360.0])
STATE_A = EllipseState([-102.5, 117.5], [47.5, 67.5], "C7eq", periods=PERIODS)
STATE_B = EllipseState([70.0, -75.0], [20.0, 40.0], "C7ax", periods=PERIODS)
PAPER_STATES = {
    "alpha_R": BoxState([-120.0, -100.0], [0.0, 50.0], "alpha_R"),
    "PII": BoxState([-120.0, 100.0], [0.0, 180.0], "PII"),
    "alpha_L": BoxState([0.0, -50.0], [120.0, 100.0], "alpha_L"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Variational alanine committor/MFPT from weighted lineage .dat files."
    )
    parser.add_argument("--data-dir", default="inputs/AD/we")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--tag", default="alanine_weighted_we")
    parser.add_argument("--frame-interval-ps", type=float, default=1.0)
    return parser.parse_args()


def weighted_state_average(values, points, weights, state):
    mask = state.contains(points)
    state_weights = weights[mask]
    if state_weights.sum() <= 0:
        return float("nan")
    state_weights = state_weights / state_weights.sum()
    return float(np.sum(state_weights * values[mask]))


def solve_pair(
    model,
    basis,
    q_points,
    q_weights,
    source,
    target,
    pairs,
    segments,
    frame_interval_ps=1.0,
):
    committor = solve_committor(
        model,
        basis,
        source,
        target,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=17,
    )
    mfpt = solve_mfpt(
        model,
        basis,
        target,
        q_points,
        q_weights,
        ridge=1e-4,
        boundary_penalty=1e5,
        boundary_resolution=17,
    )
    raw_values = mfpt.evaluate(basis, pairs.start)
    raw_mfpt = weighted_state_average(raw_values, pairs.start, pairs.weights, source)
    hill = evaluate_hill_rate(
        segments,
        source,
        target,
        lambda points: committor.evaluate(basis, points),
        frame_interval=frame_interval_ps,
    )
    hill_mfpt = hill.get("mfpt", np.nan)
    scale = raw_mfpt / hill_mfpt if np.isfinite(hill_mfpt) and hill_mfpt > 0 else np.nan
    return {
        "committor": committor,
        "mfpt": mfpt,
        "raw_mfpt_frames": raw_mfpt,
        "raw_rate_per_ns": 1000.0 / raw_mfpt,
        "hill": hill,
        "hill_mfpt_ps": hill_mfpt,
        "hill_rate_per_ns": 1000.0 * hill.get("rate", np.nan),
        "clock_scale_raw_over_hill": scale,
        "boundary_rmse_committor": committor.boundary_rmse,
        "boundary_rmse_mfpt": mfpt.boundary_rmse,
    }


def local_calibration_candidates():
    radius = np.array([18.0, 18.0])
    return [
        (
            "C7eq phi local",
            EllipseState([-125.0, 120.0], radius, "source", periods=PERIODS),
            EllipseState([-80.0, 120.0], radius, "target", periods=PERIODS),
        ),
        (
            "C7eq psi local",
            EllipseState([-102.5, 95.0], radius, "source", periods=PERIODS),
            EllipseState([-102.5, 145.0], radius, "target", periods=PERIODS),
        ),
        (
            "alpha_R phi local",
            EllipseState([-100.0, -60.0], radius, "source", periods=PERIODS),
            EllipseState([-60.0, -60.0], radius, "target", periods=PERIODS),
        ),
        (
            "alpha_R psi local",
            EllipseState([-80.0, -65.0], radius, "source", periods=PERIODS),
            EllipseState([-80.0, -25.0], radius, "target", periods=PERIODS),
        ),
        (
            "PII phi local",
            EllipseState([-105.0, 145.0], radius, "source", periods=PERIODS),
            EllipseState([-65.0, 145.0], radius, "target", periods=PERIODS),
        ),
        (
            "C7ax psi local",
            EllipseState([70.0, -105.0], radius, "source", periods=PERIODS),
            EllipseState([70.0, -45.0], radius, "target", periods=PERIODS),
        ),
    ]


def accepted_calibration_scales(calibrations):
    accepted = []
    for item in calibrations:
        if "error" in item:
            continue
        hill = item.get("hill", {})
        scale = item.get("clock_scale_raw_over_hill", np.nan)
        if not np.isfinite(scale) or scale <= 0:
            continue
        if hill.get("effective_exit_count", 0.0) < 1000.0:
            continue
        mean_q = hill.get("mean_q_on_exits", np.nan)
        if not np.isfinite(mean_q) or not (1e-3 <= mean_q <= 0.999):
            continue
        if item.get("boundary_rmse_committor", np.inf) > 0.07:
            continue
        accepted.append(scale)
    return accepted


def serializable_pair(result):
    return {
        key: value
        for key, value in result.items()
        if key not in {"committor", "mfpt"}
    }


def main():
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    data_dir = PROJECT / args.data_dir
    segments = load_lineage_dat_segments(
        [data_dir / f"lineage_{index}.dat" for index in range(4)],
        cache_path=PACKAGE_ROOT / "cache" / f"{args.tag}_segments_beta_{args.beta:g}.npz",
        periods=PERIODS,
        beta=args.beta,
    )
    pairs = transition_pairs(segments, lag_steps=1)
    pairs = pairs.weighted_resample(360_000, seed=23)
    diffusion = estimate_binned_diffusion(
        pairs,
        frame_interval=args.frame_interval_ps,
        bins=(72, 72),
        domain=DOMAIN,
        smooth_sigma=0.75,
        periodic=(True, True),
        periods=PERIODS,
    )
    q_points, q_weights = empirical_quadrature(pairs, size=200_000, seed=29)
    basis = PeriodicFourierBasis(PERIODS, (6, 6))
    model = build_dirichlet_model(q_points, q_weights, basis, diffusion)

    c7_a_to_b = solve_pair(
        model,
        basis,
        q_points,
        q_weights,
        STATE_A,
        STATE_B,
        pairs,
        segments,
        frame_interval_ps=args.frame_interval_ps,
    )
    c7_b_to_a = solve_pair(
        model,
        basis,
        q_points,
        q_weights,
        STATE_B,
        STATE_A,
        pairs,
        segments,
        frame_interval_ps=args.frame_interval_ps,
    )

    calibration_results = []
    for label, source, target in local_calibration_candidates():
        try:
            result = solve_pair(
                model,
                basis,
                q_points,
                q_weights,
                source,
                target,
                pairs,
                segments,
                frame_interval_ps=args.frame_interval_ps,
            )
            result = serializable_pair(result)
            result["label"] = label
            calibration_results.append(result)
        except Exception as exc:
            calibration_results.append({"label": label, "error": str(exc)})

    accepted_scales = accepted_calibration_scales(calibration_results)
    local_clock_scale = float(np.median(accepted_scales)) if accepted_scales else float("nan")
    for result in (c7_a_to_b, c7_b_to_a):
        result["local_calibrated_mfpt_ps"] = (
            result["raw_mfpt_frames"] / local_clock_scale
            if np.isfinite(local_clock_scale)
            else float("nan")
        )
        result["local_calibrated_rate_per_ns"] = (
            1000.0 / result["local_calibrated_mfpt_ps"]
            if np.isfinite(result["local_calibrated_mfpt_ps"])
            and result["local_calibrated_mfpt_ps"] > 0
            else float("nan")
        )

    axis = np.linspace(-180.0, 180.0, 241)
    phi, psi = np.meshgrid(axis, axis, indexing="ij")
    grid = np.column_stack([phi.ravel(), psi.ravel()])
    q_grid = np.clip(c7_a_to_b["committor"].evaluate(basis, grid), 0.0, 1.0).reshape(phi.shape)
    t_to_a = c7_b_to_a["mfpt"].evaluate(basis, grid).reshape(phi.shape)
    t_to_b = c7_a_to_b["mfpt"].evaluate(basis, grid).reshape(phi.shape)

    paper_pairs = {}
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
        paper_pairs[f"{source_name}_to_{target_name}"] = serializable_pair(
            solve_pair(model, basis, q_points, q_weights, source, target, pairs, segments)
        )
        if np.isfinite(local_clock_scale):
            paper_pairs[f"{source_name}_to_{target_name}"]["local_calibrated_mfpt_ps"] = (
                paper_pairs[f"{source_name}_to_{target_name}"]["raw_mfpt_frames"]
                / local_clock_scale
            )
            paper_pairs[f"{source_name}_to_{target_name}"]["local_calibrated_rate_per_ns"] = (
                1000.0
                / paper_pairs[f"{source_name}_to_{target_name}"]["local_calibrated_mfpt_ps"]
            )

    summary = {
        "data": {
            "segments": int(segments.n_segments),
            "frames": int(segments.frames.shape[0]),
            "data_dir": str(data_dir),
            "has_bias_reweighting": segments.frame_weights is not None,
            "bias_beta": float(args.beta),
            "frame_interval_ps": float(args.frame_interval_ps),
            "iteration_weight_sums": {
                str(iteration): float(segments.weights[segments.iterations == iteration].sum())
                for iteration in (1, 2, 3, 10, 50, 100)
            },
        },
        "c7eq_to_c7ax": serializable_pair(c7_a_to_b),
        "c7ax_to_c7eq": serializable_pair(c7_b_to_a),
        "local_clock_calibration": {
            "method": "median raw-variational/Hill scale over accepted local calibration pairs",
            "accepted_scales": accepted_scales,
            "scale": local_clock_scale,
            "calibration_pairs": calibration_results,
        },
        "paper_states": paper_pairs,
    }
    (RESULTS / f"{args.tag}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_outputs(
        phi,
        psi,
        q_grid,
        t_to_a,
        t_to_b,
        c7_a_to_b,
        c7_b_to_a,
        local_clock_scale,
        args.tag,
    )
    print(json.dumps(summary, indent=2))


def draw_state(ax, state, color="white"):
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    curve = state.center + np.column_stack(
        [state.radii[0] * np.cos(theta), state.radii[1] * np.sin(theta)]
    )
    curve = (curve + 180.0) % 360.0 - 180.0
    jumps = np.any(np.abs(np.diff(curve, axis=0)) > 120.0, axis=1)
    start = 0
    for jump in np.flatnonzero(jumps):
        if jump + 1 - start > 1:
            ax.plot(curve[start : jump + 1, 0], curve[start : jump + 1, 1], color=color, linewidth=1.2)
        start = jump + 1
    if curve.shape[0] - start > 1:
        ax.plot(curve[start:, 0], curve[start:, 1], color=color, linewidth=1.2)


def plot_outputs(phi, psi, q_grid, t_to_a, t_to_b, a_to_b, b_to_a, local_clock_scale, tag):
    scale_to_a = local_clock_scale
    scale_to_b = local_clock_scale
    fields = [
        (q_grid, "committor C7eq -> C7ax", "RdBu_r", 0.0, 1.0),
        (t_to_a, "raw MFPT to C7eq", "magma", 0.0, np.nanpercentile(t_to_a, 97)),
        (t_to_b, "raw MFPT to C7ax", "magma", 0.0, np.nanpercentile(t_to_b, 97)),
        (t_to_a / scale_to_a, f"local-calibrated MFPT to C7eq\nC7ax->C7eq={b_to_a['local_calibrated_mfpt_ps']:.2f} ps", "magma", 0.0, np.nanpercentile(t_to_a / scale_to_a, 97)),
        (t_to_b / scale_to_b, f"local-calibrated MFPT to C7ax\nC7eq->C7ax={a_to_b['local_calibrated_mfpt_ps']:.2f} ps", "magma", 0.0, np.nanpercentile(t_to_b / scale_to_b, 97)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes = axes.ravel()
    for ax, (field, title, cmap, vmin, vmax) in zip(axes, fields):
        im = ax.imshow(
            np.clip(field.T, vmin, vmax),
            origin="lower",
            extent=[-180, 180, -180, 180],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        draw_state(ax, STATE_A)
        draw_state(ax, STATE_B)
        ax.set_title(title)
        ax.set_xlabel("phi")
        ax.set_ylabel("psi")
        fig.colorbar(im, ax=ax, shrink=0.82)
    axes[-1].axis("off")
    fig.suptitle("Weighted alanine WE variational committor and MFPT", fontsize=14, fontweight="bold")
    fig.savefig(RESULTS / f"{tag}_outputs.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
