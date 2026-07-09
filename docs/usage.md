# Using `committor-kmc`

This document describes the end-to-end workflow used by the package.

## 1. Choose Collective Variables and States

The package assumes the dynamics have already been projected into collective
variables (CVs). For a two-dimensional system, each frame is a row like:

```text
x y
```

or, for biased parGaMD-style inputs:

```text
x y dV
```

where frame weights are multiplied by `exp(beta * dV)`.

States are represented by objects with two methods:

- `contains(points) -> bool array`
- `collocation_points(resolution) -> points`

Built-in states:

- `BoxState`
- `EllipseState`

## 2. Load Weighted Trajectory Segments

```python
from committor_kmc import load_lineage_dat_segments, transition_pairs

segments = load_lineage_dat_segments(paths, beta=1.0)
pairs = transition_pairs(segments, lag_steps=1, domain=domain)
```

Each transition pair has a starting point, stopping point, and statistical
weight. The weights are used both for diffusion estimation and empirical
quadrature.

## 3. Estimate the Diffusion Tensor

```python
from committor_kmc import estimate_binned_diffusion

diffusion = estimate_binned_diffusion(
    pairs,
    frame_interval=1.0,
    bins=(64, 64),
    domain=domain,
    smooth_sigma=0.8,
)
```

This estimates the Kramers-Moyal second moment

```text
a_ij(z) ~= E[(Z_{t+dt,i} - Z_{t,i})(Z_{t+dt,j} - Z_{t,j}) | Z_t = z] / dt
```

The tensor `a(z)` is the diffusion tensor entering the variational Dirichlet
form.

## 4. Build the Variational Model

```python
from committor_kmc import CosineTensorBasis, empirical_quadrature
from committor_kmc import build_dirichlet_model

quad_points, quad_weights = empirical_quadrature(pairs, size=200_000, seed=31)
basis = CosineTensorBasis(domain, (12, 10))
model = build_dirichlet_model(quad_points, quad_weights, basis, diffusion)
```

The stiffness matrix approximates

```text
0.5 * integral grad(f)^T a(z) grad(g) dmu(z)
```

where `mu` is represented by weighted empirical samples.

## 5. Solve Committors and MFPTs

```python
from committor_kmc import solve_committor, solve_mfpt

q = solve_committor(model, basis, state_a, state_b)
T = solve_mfpt(model, basis, target_state, quad_points, quad_weights)
```

The committor solves `Lq = 0` with `q=0` on `A` and `q=1` on `B`.
The MFPT solves `LT = -1` with `T=0` on the target.

## 6. Build a CTMC Rate Matrix

For a multi-state model, use the standard escape/branching decomposition:

1. For each source state `X`, solve the MFPT to the union of all other states.
2. Solve branching committors between the possible destination states.
3. Set `k_XY = p_XY / tau_X`.
4. Set `K[X, X] = -sum_Y k_XY`.

The helper functions in `committor_kmc.kmc` then validate and analyze `K`.

## 7. Run KMC and TPT

```python
from committor_kmc import (
    gillespie,
    mfpt_matrix,
    stationary_distribution,
    tpt_reactive_flux,
)

pi = stationary_distribution(K)
tau = mfpt_matrix(K)
trajectory = gillespie(K, start_state=0, t_max=50_000)
tpt = tpt_reactive_flux(K, pi, source_state=0, sink_state=1)
```

`mfpt_matrix(K)` is generally not symmetric, even if the underlying dynamics
are reversible. Reversibility implies detailed balance, not equal directional
first-passage times.

## 8. Units and Clock Calibration

Committor fields are invariant to a global scaling of the diffusion tensor.
MFPTs and rates are not. To get physical units, either:

- use the correct physical `frame_interval`, and a diffusion estimate with the
  correct absolute scale; or
- calibrate one global clock factor against an independently measured MFPT,
  flux, or Hill-relation estimate.

