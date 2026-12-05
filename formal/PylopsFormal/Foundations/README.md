# Foundations

Definitions shared by every other layer. Nothing here mentions a specific
operator or solver.

| File | Status | Content |
|------|--------|---------|
| `Norms.lean` | done | ℓ1 norm of model vectors, Hölder (ℓ∞/ℓ1) |
| `LinearOperator.lean` | planned | The operator contract: a PyLops operator is modelled as a continuous linear map `E →L[𝕜] F` with `rmatvec` its adjoint. Adjointness of combinators (`VStack`, `HStack`, `Block`, `BlockDiag`, `Kronecker`, `+`, `@`, scaling, `.H`) proved once. |
| `RealLinear.lean` | planned | `Real`, `Imag` and `Conj` are only ℝ-linear: their adjoint is taken with respect to the real inner product `Re⟪·,·⟫`. |
| `Discrete.lean` | planned | Index conventions shared by operator models: flattening of `dims`, `axis`, zero padding, circular vs. linear boundaries. |
| `Fourier.lean` | planned | Discrete Fourier transform on `Fin n` and its unitarity, used by FFT-based operators. |
