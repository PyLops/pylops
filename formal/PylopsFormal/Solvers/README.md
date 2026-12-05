# Solvers

One file per solver, mirroring the Python module that defines it:

```
Solvers/<Module>/<Solver>.lean
```

| Python module | Lean folder |
|---------------|-------------|
| `pylops.optimization.cls_basic` | `Solvers/Basic/` |
| `pylops.optimization.cls_leastsquares` | `Solvers/LeastSquares/` |
| `pylops.optimization.cls_sparsity` | `Solvers/Sparsity/` |

For example, `ISTA` goes in `Solvers/Sparsity/ISTA.lean`.

## What a solver file proves

Each file models one iteration of the solver (the body of `step`) over an
abstract operator `A : E →L[𝕜] F` between Hilbert spaces and proves the
obligations listed for it in `formal/inventory.toml`, for example:

- `fixed_point`: fixed points of the iteration are minimizers of the problem;
- `descent`: the objective does not increase (under the step-size condition);
- `rate`: convergence rate, e.g., `O(1/k)` for ISTA, `O(1/k²)` for FISTA;
- `equivalence`: two formulations have the same solution (e.g., normal
  equations vs. regularized inversion).

## Rules

- Import `Foundations`, `Problems` and `Prox`. **Never import `Operators`**: a
  solver theorem must hold for every operator that satisfies the `adjoint`
  obligation, so that proving `n` operators and `m` solvers covers all `n × m`
  combinations.
- Objectives and certificates that several solvers share (e.g., the lasso
  objective solved by ISTA, FISTA and SPGL1) belong in `Problems/`, not here.
- Stopping criteria based on certificates are proved in `Problems/` and only
  referenced here.
