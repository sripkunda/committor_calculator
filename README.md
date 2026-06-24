# committor-calculator

Direct variational committor and MFPT utilities for reversible diffusion models
in collective-variable space.

The library uses:

1. weighted trajectory increments to estimate the local KM diffusion tensor;
2. basis gradients and empirical quadrature to construct the Dirichlet form;
3. constrained variational solves for committors and MFPTs;
4. an optional externally measured MFPT to calibrate one global diffusion
   clock factor.

## Layout

- `src/committor_calculator/`: reusable library
- `notebooks/`: double-well and alanine examples
- `scripts/`: reproducible benchmark and notebook builders
- `tests/`: scaling and boundary-condition checks

Large trajectory files are intentionally not copied into this folder. The
notebooks reference the GEXF files in the parent project directory.

## Install

```bash
python -m pip install -e .
```

MFPTs have physical units only when `frame_interval` is the physical time
between saved trajectory frames or when an independent MFPT calibration is
provided.
