# Direct variational framework

For a reversible diffusion in CV coordinates `z`,

```math
dZ_t=b(Z_t)\,dt+\sigma(Z_t)\,dW_t,
\qquad a(z)=\sigma(z)\sigma(z)^T.
```

The reversible Dirichlet form is

```math
\mathcal E(f,g)
=-\langle f,Lg\rangle_\mu
=\frac12\int \nabla f(z)^T a(z)\nabla g(z)\,d\mu(z).
```

The implementation estimates `a(z)` from short trajectory increments:

```math
\hat a(z)
=\frac{1}{\Delta t}
\mathbb E[\Delta Z\Delta Z^T\mid Z_t\approx z].
```

The conditional moments are binned, smoothed, interpolated, symmetrized, and
projected onto the positive-semidefinite cone.

For a basis vector `phi(z)`, the stiffness matrix is

```math
K_{ij}
=\frac12\int
\nabla\phi_i(z)^T a(z)\nabla\phi_j(z)\,d\mu(z).
```

Empirical weighted quadrature approximates this integral.

## Committor

The committor satisfies

```math
Lq=0,\qquad q|_A=0,\qquad q|_B=1.
```

It is the minimizer of

```math
\frac12 c^TKc
```

for `q(z)=phi(z)^Tc`, subject to the state boundary values. Boundary values are
enforced with dense state collocation and a large quadratic penalty.

No double-well reflection symmetry is imposed. Cosine functions are used
because they are compatible with the bounded CV domain; periodic Fourier
functions are used for alanine backbone angles.

## MFPT

The MFPT to target `B` satisfies

```math
LT_B=-1,\qquad T_B|_B=0.
```

Its weak form is

```math
\mathcal E(v,T_B)
=\int_{\Omega\setminus B}v(z)\,d\mu(z).
```

In the basis, the source vector is

```math
m_i=\int_{\Omega\setminus B}\phi_i(z)\,d\mu(z),
```

and the variational objective is

```math
\frac12c^TKc-m^Tc.
```

## Scalar clock calibration

Suppose the estimated diffusion has the correct spatial structure but an
unknown state-independent multiplier:

```math
a_{\mathrm{true}}(z)=\alpha a_{\mathrm{raw}}(z).
```

Committors are unchanged by `alpha`. MFPTs scale as

```math
T_{\mathrm{true}}=T_{\mathrm{raw}}/\alpha.
```

Given one independently measured calibration MFPT,

```math
\alpha=T_{\mathrm{raw}}/T_{\mathrm{known}}.
```

This assumption must be validated on additional targets. If the inferred
ratios vary by target, the KM error is spatial rather than a single missing
clock factor, and scalar calibration is invalid.

Calibration passages must come from genuinely continuous trajectories or a
correct WE flux/renewal estimator. A collection of disconnected or recycled
segments must not be treated as ordinary uncensored first-passage trajectories.
