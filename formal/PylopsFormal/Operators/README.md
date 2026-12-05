# Operators

One file per operator, mirroring the Python package layout:

```
Operators/<Subpackage>/<Operator>.lean
```

| Python module | Lean folder |
|---------------|-------------|
| `pylops.basicoperators` | `Operators/BasicOperators/` |
| `pylops.signalprocessing` | `Operators/SignalProcessing/` |
| `pylops.avo` | `Operators/Avo/` |
| `pylops.waveeqprocessing` | `Operators/WaveEqProcessing/` |
| `pylops.medical` | `Operators/Medical/` |

For example, `pylops.signalprocessing.Convolve1D` goes in
`Operators/SignalProcessing/Convolve1D.lean`, in namespace
`PylopsFormal.Operators.Convolve1D`.

## What an operator file proves

Each file defines the discrete forward model of the operator as a function on
`Fin n → 𝕜` (exactly what `_matvec` computes, index by index) and the discrete
model of `_rmatvec`, and discharges the obligations listed for it in
`formal/inventory.toml`:

- `adjoint` (every operator): the `_rmatvec` model is the adjoint of the
  `_matvec` model, i.e., `⟪A x, y⟫ = ⟪x, Aᴴ y⟫`. This is the hypothesis that
  every solver theorem assumes, and the statement `dottest` samples.
- family-specific obligations, such as `isometry` (`AᴴA = I`, e.g., orthonormal
  FFT, DCT, orthogonal wavelets), `coisometry` (`AAᴴ = I`, e.g., `Restriction`),
  `tight_frame` (e.g., `UDCT`), or `self_adjoint`.

## Rules

- Import only `PylopsFormal.Foundations.*`. Never import `Problems`, `Prox` or
  `Solvers`: an operator does not know which solver will use it.
- Combinators (`VStack`, `HStack`, `Block`, `BlockDiag`, `Kronecker`, sums,
  products, scaling, `.H`) do not get per-operator proofs: their adjointness
  follows from that of their blocks and is proved once in
  `Foundations/LinearOperator.lean`.
- Add the main theorems to `AxiomCheck.lean` and set the obligation to
  `"proved"` in `inventory.toml`.
