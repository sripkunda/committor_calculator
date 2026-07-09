# Alanine Dipeptide Scripts

Final paper-facing scripts for alanine dipeptide in `(phi, psi)` CV space.

## Committor and MFPT Fields

```bash
python scripts/alanine_dipeptide/compute_committor.py
```

Uses weighted lineage `.dat` files from `inputs/AD/we` by default and writes
figures/summaries under `committor_kmc/results/`.

## State-to-State Rates

```bash
python scripts/alanine_dipeptide/compute_rates.py
```

Computes paper-state rates using the variational framework and Hill-style
trajectory flux estimates.

