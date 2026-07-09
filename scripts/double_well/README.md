# Muller-Brown / Double-Well Scripts

Final paper-facing scripts for the two-dimensional Muller-Brown-style
symmetric double-well benchmark.

## Committor and MFPT Fields

```bash
python scripts/double_well/compute_committor.py
```

Computes the two-state committor/MFPT comparison.

## Three-State Rates

```bash
python scripts/double_well/compute_rates.py
```

Computes the symmetric three-state rate matrix for states `A`, `B`, and `C`
using the variational escape/branching decomposition.

## Kinetic Monte Carlo

```bash
python scripts/double_well/run_kmc.py
```

Runs KMC diagnostics from the calibrated rate matrix produced by
`compute_rates.py`.

