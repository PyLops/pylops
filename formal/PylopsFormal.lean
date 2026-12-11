module

public import PylopsFormal.Foundations.Norms
public import PylopsFormal.Problems.Lasso
public import PylopsFormal.Prox.SoftThreshold

/-!
# PyLops formal proofs

Root module: imports every module of the library so that `lake build` checks
all of them. Layers (see `formal/README.md`): `Foundations` (spaces, norms,
operator contract), `Operators` (per-operator obligations), `Prox`
(thresholding maps), `Problems` (objectives and certificates) and `Solvers`
(per-solver guarantees, generic in the operator).
-/
