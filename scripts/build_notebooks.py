from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def code(source):
    return nbf.v4.new_code_cell(source.strip())


def markdown(source):
    return nbf.v4.new_markdown_cell(source.strip())


def make_notebook(title, cells):
    notebook = nbf.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["cells"] = [markdown(f"# {title}")] + cells
    return notebook


def double_well_notebook():
    return make_notebook(
        "Symmetric double well: direct variational committor",
        [
            markdown(
                """
This notebook uses the direct KM diffusion-tensor Dirichlet formulation.
No reflection symmetry is imposed on the solution. The analytical grid solve
is used only after fitting to evaluate accuracy.

The GEXF file does not contain trustworthy physical time metadata, so MFPT
calibration is kept separate from the committor calculation.
"""
            ),
            code(
                """
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

PACKAGE_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd() / "committor_calculator"
PROJECT_ROOT = PACKAGE_ROOT.parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from committor_calculator import (
    BoxState, CosineTensorBasis, build_dirichlet_model,
    empirical_quadrature, estimate_binned_diffusion,
    load_gexf_segments, solve_committor, solve_mfpt, transition_pairs,
)
from committor_calculator.diagnostics import weighted_correlation, weighted_rmse
from committor_calculator.reference import (
    build_reversible_grid_generator, solve_reference_committor,
    solve_reference_mfpt, weighted_state_average,
)

DOMAIN = np.array([[-2.0, 2.0], [-1.0, 2.5]])
BETA = 1.1
FRAME_INTERVAL = 1.0  # arbitrary saved-frame unit until calibrated
"""
            ),
            code(
                """
def potential(x, y):
    return (
        3*np.exp(-x**2-(y-1/3)**2)
        - 3*np.exp(-x**2-(y-5/3)**2)
        - 5*np.exp(-(x-1)**2-y**2)
        - 5*np.exp(-(x+1)**2-y**2)
        + 0.2*x**4 + 0.2*(y-1/3)**4
    )

segments = load_gexf_segments(
    PROJECT_ROOT / "lineage_graph_merged.gexf",
    PACKAGE_ROOT / "cache" / "double_well_segments.npz",
)
pairs = transition_pairs(segments, lag_steps=1, domain=DOMAIN)
pairs = pairs.weighted_resample(250_000, seed=17)

diffusion = estimate_binned_diffusion(
    pairs, FRAME_INTERVAL, bins=(56, 49), domain=DOMAIN,
    smooth_sigma=1.2,
)
quadrature_points, quadrature_weights = empirical_quadrature(
    pairs, size=120_000, seed=31
)

left = minimize(lambda z: potential(z[0], z[1]), [-1.0, 0.0]).x
right = minimize(lambda z: potential(z[0], z[1]), [1.0, 0.0]).x
print("pairs used:", pairs.start.shape[0])
print("metastable minima:", left, right)
"""
            ),
            code(
                """
basis = CosineTensorBasis(DOMAIN, (10, 8))
model = build_dirichlet_model(
    quadrature_points, quadrature_weights, basis, diffusion
)
roughness = basis.roughness_penalty(power=1)

reference_generator, reference_points, stationary, X, Y = (
    build_reversible_grid_generator(
        potential, DOMAIN, shape=(140, 140), diffusion=1.0, beta=BETA
    )
)

results = {}
for side in (0.1, 0.2, 0.4):
    state_a = BoxState.from_center(left, side, name="A")
    state_b = BoxState.from_center(right, side, name="B")
    solution = solve_committor(
        model, basis, state_a, state_b,
        ridge=1e-3, boundary_penalty=1e5,
        regularization_matrix=roughness,
    )
    learned_raw = solution.evaluate(basis, reference_points)
    learned = np.clip(learned_raw, 0.0, 1.0)
    reference = solve_reference_committor(
        reference_generator, reference_points, state_a, state_b
    )
    result = {
        "state_a": state_a, "state_b": state_b,
        "learned": learned, "reference": reference,
        "rmse": weighted_rmse(learned, reference, stationary),
        "correlation": weighted_correlation(learned, reference, stationary),
        "boundary_rmse": solution.boundary_rmse,
        "raw_range": (learned_raw.min(), learned_raw.max()),
    }
    results[side] = result
    print(side, {
        key: value for key, value in result.items()
        if key not in {"state_a", "state_b", "learned", "reference"}
    })
"""
            ),
            code(
                """
side = 0.1
result = results[side]
difference = result["learned"] - result["reference"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
for axis, values, title, limits in (
    (axes[0], result["reference"], "analytical reference", (0, 1)),
    (axes[1], result["learned"], "direct variational committor", (0, 1)),
    (axes[2], difference, "difference", (-0.1, 0.1)),
):
    image = axis.pcolormesh(
        X, Y, values.reshape(X.shape), shading="auto",
        cmap="RdBu_r", vmin=limits[0], vmax=limits[1],
    )
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title(title)
    fig.colorbar(image, ax=axis)
plt.show()
"""
            ),
            markdown(
                """
The next cell computes raw variational MFPT fields. Their relative spatial
shape is meaningful, but their physical scale requires an independently timed
calibration MFPT. Use `model.scaled(raw_mfpt / known_mfpt)` only after checking
the same factor on held-out calibration targets.
"""
            ),
            code(
                """
state_a = results[0.1]["state_a"]
state_b = results[0.1]["state_b"]
t_to_a = solve_mfpt(
    model, basis, state_a, quadrature_points, quadrature_weights,
    ridge=1e-3, regularization_matrix=roughness,
)
t_to_b = solve_mfpt(
    model, basis, state_b, quadrature_points, quadrature_weights,
    ridge=1e-3, regularization_matrix=roughness,
)
raw_to_a = t_to_a.evaluate(basis, reference_points)
raw_to_b = t_to_b.evaluate(basis, reference_points)
print(
    "raw B -> A MFPT:",
    weighted_state_average(raw_to_a, reference_points, stationary, state_b),
)
print(
    "raw A -> B MFPT:",
    weighted_state_average(raw_to_b, reference_points, stationary, state_a),
)
"""
            ),
        ],
    )


def alanine_notebook():
    return make_notebook(
        "Alanine dipeptide: direct periodic variational committor",
        [
            markdown(
                """
This notebook reproduces the successful periodic variational methodology:
KM estimates the local full diffusion tensor in `(phi, psi)`, and a periodic
Fourier basis minimizes the corresponding Dirichlet energy.
"""
            ),
            code(
                """
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

PACKAGE_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd() / "committor_calculator"
PROJECT_ROOT = PACKAGE_ROOT.parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from committor_calculator import (
    EllipseState, PeriodicFourierBasis, build_dirichlet_model,
    empirical_quadrature, estimate_binned_diffusion,
    load_gexf_segments, solve_committor, solve_mfpt, transition_pairs,
)

PERIODS = np.array([360.0, 360.0])
DOMAIN = np.array([[-180.0, 180.0], [-180.0, 180.0]])
FRAME_INTERVAL = 1.0
state_a = EllipseState(
    [-102.5, 117.5], [47.5, 67.5], "C7eq", periods=PERIODS
)
state_b = EllipseState(
    [70.0, -75.0], [20.0, 40.0], "C7ax", periods=PERIODS
)
"""
            ),
            code(
                """
segments = load_gexf_segments(
    PROJECT_ROOT / "lineage_graph_merged_alanine_dipeptide.gexf",
    PACKAGE_ROOT / "cache" / "alanine_segments.npz",
    periods=PERIODS,
)
pairs = transition_pairs(segments, lag_steps=1)
pairs = pairs.weighted_resample(250_000, seed=23)
diffusion = estimate_binned_diffusion(
    pairs, FRAME_INTERVAL, bins=(72, 72), domain=DOMAIN,
    smooth_sigma=0.0, periodic=(True, True), periods=PERIODS,
)
quadrature_points, quadrature_weights = empirical_quadrature(
    pairs, size=140_000, seed=29
)
print("segments:", segments.n_segments, "pairs used:", pairs.start.shape[0])
"""
            ),
            code(
                """
basis = PeriodicFourierBasis(PERIODS, (7, 7))
model = build_dirichlet_model(
    quadrature_points, quadrature_weights, basis, diffusion
)
solution = solve_committor(
    model, basis, state_a, state_b,
    ridge=1e-3, boundary_penalty=1e5, boundary_resolution=17,
)

axis = np.linspace(-180.0, 180.0, 181)
phi, psi = np.meshgrid(axis, axis, indexing="ij")
grid = np.column_stack([phi.ravel(), psi.ravel()])
raw_q = solution.evaluate(basis, grid)
q = np.clip(raw_q, 0.0, 1.0).reshape(phi.shape)
print("boundary RMSE:", solution.boundary_rmse)
print("raw grid range:", raw_q.min(), raw_q.max())
"""
            ),
            code(
                """
density, _, _ = np.histogram2d(
    pairs.start[:, 0], pairs.start[:, 1],
    bins=180, range=[[-180, 180], [-180, 180]],
    weights=pairs.weights,
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
image = axes[0].imshow(
    np.log10(density.T + 1e-12), origin="lower",
    extent=[-180, 180, -180, 180], cmap="magma", aspect="equal",
)
fig.colorbar(image, ax=axes[0], label="log weighted density")
axes[0].set_title("WE CV density")
image = axes[1].imshow(
    q.T, origin="lower", extent=[-180, 180, -180, 180],
    cmap="RdBu_r", vmin=0, vmax=1, aspect="equal",
)
axes[1].contour(
    phi, psi, q, levels=[0.1, 0.25, 0.5, 0.75, 0.9],
    colors="black", linewidths=0.6,
)
fig.colorbar(image, ax=axes[1], label="q")
axes[1].set_title("direct variational committor")
for plot_axis in axes:
    plot_axis.set_xlabel(r"$\\phi$ (degrees)")
    plot_axis.set_ylabel(r"$\\psi$ (degrees)")
plt.show()
"""
            ),
            markdown(
                """
Raw MFPT fields can be computed from the same Dirichlet model. Their absolute
clock must be calibrated with an independently measured continuous-trajectory
or WE flux MFPT. The committor does not require this calibration.
"""
            ),
            code(
                """
t_to_a = solve_mfpt(
    model, basis, state_a, quadrature_points, quadrature_weights,
    ridge=1e-3,
)
t_to_b = solve_mfpt(
    model, basis, state_b, quadrature_points, quadrature_weights,
    ridge=1e-3,
)
print("raw MFPT boundary RMSEs:", t_to_a.boundary_rmse, t_to_b.boundary_rmse)
"""
            ),
        ],
    )


def main():
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    nbf.write(
        double_well_notebook(), NOTEBOOKS / "symmetric_double_well.ipynb"
    )
    nbf.write(
        alanine_notebook(), NOTEBOOKS / "alanine_dipeptide.ipynb"
    )


if __name__ == "__main__":
    main()
