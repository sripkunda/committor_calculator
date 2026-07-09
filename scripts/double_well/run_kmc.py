from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from committor_kmc import (
    gillespie,
    mfpt_matrix,
    sample_first_passage_times,
    stationary_distribution,
    time_weighted_populations,
    validate_rate_matrix,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PACKAGE_ROOT / "results" / "mb_three_state_variational"
DEFAULT_OUTPUT = DEFAULT_INPUT / "kmc"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run KMC diagnostics from the Muller-Brown learned rate matrix."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--matrix", default="K_hill_calibrated.npy")
    parser.add_argument("--labels", default="labels.npy")
    parser.add_argument("--t-max", type=float, default=50_000.0)
    parser.add_argument("--n-fpt", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def plot_populations(labels, pi, pi_kmc, output_dir):
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, pi, width, label="K stationary", color="#4477aa")
    ax.bar(x + width / 2, pi_kmc, width, label="KMC trajectory", color="#cc6677")
    ax.set_xticks(x, labels)
    ax.set_ylabel("population")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "populations.png", dpi=180)
    plt.close(fig)


def plot_mfpt_matrix(labels, tau, fpt_means, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    panels = [
        (tau, "CTMC MFPT", "viridis"),
        (fpt_means, "KMC sample mean", "viridis"),
        (fpt_means - tau, "KMC - CTMC", "coolwarm"),
    ]
    vmax = max(np.nanmax(np.abs(tau)), np.nanmax(np.abs(fpt_means)))
    err = max(np.nanmax(np.abs(fpt_means - tau)), 1e-12)
    for ax, (matrix, title, cmap) in zip(axes, panels):
        if "KMC -" in title:
            im = ax.imshow(matrix, cmap=cmap, vmin=-err, vmax=err)
        else:
            im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=vmax)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("to")
        ax.set_ylabel("from")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(output_dir / "mfpt_matrix.png", dpi=180)
    plt.close(fig)


def plot_fpt_distributions(labels, fpts, output_dir):
    n_pairs = len(fpts)
    n_cols = 3
    n_rows = int(np.ceil(n_pairs / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, ((i, j), values) in zip(axes, fpts.items()):
        upper = np.quantile(values, 0.995)
        ax.hist(values, bins=np.linspace(0.0, upper, 60), density=True, alpha=0.7)
        ax.axvline(values.mean(), color="black", linestyle=":", label=f"mean={values.mean():.2f}")
        ax.set_title(f"{labels[i]} -> {labels[j]}")
        ax.set_xlabel("first passage time")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    for ax in axes[n_pairs:]:
        ax.axis("off")
    fig.savefig(output_dir / "fpt_distributions.png", dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    K = validate_rate_matrix(np.load(args.input_dir / args.matrix))
    labels = np.load(args.input_dir / args.labels)
    pi = stationary_distribution(K)
    tau = mfpt_matrix(K)

    rng = np.random.default_rng(args.seed)
    trajectory = gillespie(K, start_state=0, t_max=args.t_max, rng=rng)
    pi_kmc = time_weighted_populations(trajectory, t_max=args.t_max, n_states=K.shape[0])

    fpts = {}
    fpt_means = np.zeros_like(K, dtype=float)
    for i in range(K.shape[0]):
        for j in range(K.shape[0]):
            if i == j:
                continue
            samples = sample_first_passage_times(K, i, j, args.n_fpt, rng=rng)
            fpts[(i, j)] = samples
            fpt_means[i, j] = samples.mean()

    np.save(args.output_dir / "K_matrix.npy", K)
    np.save(args.output_dir / "pi.npy", pi)
    np.save(args.output_dir / "labels.npy", labels)
    np.savez(
        args.output_dir / "kmc_trajectory.npz",
        states=trajectory.states,
        times=trajectory.times,
        t_max=args.t_max,
    )
    np.savez(
        args.output_dir / "kmc_fpt.npz",
        **{f"{labels[i]}_{labels[j]}": values for (i, j), values in fpts.items()},
    )

    summary = {
        "labels": [str(label) for label in labels],
        "K": K.tolist(),
        "pi": pi.tolist(),
        "pi_kmc": pi_kmc.tolist(),
        "mfpt_ctmc": tau.tolist(),
        "mfpt_kmc": fpt_means.tolist(),
        "n_fpt": args.n_fpt,
        "t_max": args.t_max,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_populations(labels, pi, pi_kmc, args.output_dir)
    plot_mfpt_matrix(labels, tau, fpt_means, args.output_dir)
    plot_fpt_distributions(labels, fpts, args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"KMC outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
