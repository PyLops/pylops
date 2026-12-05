# PyLops formal proofs

This folder holds `PylopsFormal`, a Lean 4 library that proves some of the
mathematics PyLops relies on. For example, it proves that the duality gap
returned by `pylops.optimization.certificates.lasso_dualitygap` really bounds
how far an ISTA or FISTA estimate is from the optimum.

The proofs work with exact numbers and abstract Hilbert spaces rather than
arrays, so they hold on every backend (NumPy, CuPy, JAX, MPI), provided the
operator is linear and its `rmatvec` is the adjoint of its `matvec`. They say
nothing about floating-point rounding.

The full documentation, including what is proved so far and how to add a
proof, is in the PyLops docs, under "Formal verification"
(`docs/source/formal.rst`).

## How it is organized

Every guarantee about a solver applied to an operator splits into two
independent halves: the operator satisfies the linear-operator contract, and
the solver works for any operator that does. The library is layered so that
the two halves never depend on each other:

```mermaid
flowchart BT
    Foundations["Foundations<br/>spaces, norms, operator contract"]
    Operators["Operators<br/>one file per operator"]
    Prox["Prox<br/>thresholding maps"]
    Problems["Problems<br/>objectives and certificates"]
    Solvers["Solvers<br/>one file per solver"]
    Operators --> Foundations
    Prox --> Foundations
    Problems --> Foundations
    Problems --> Prox
    Solvers --> Problems
    Solvers --> Prox
    Solvers --> Foundations
```

Arrows point from a layer to the layers it may import. `Operators` and
`Solvers` never import each other, so proving each operator and each solver
once covers every combination of the two.

`inventory.toml` lists every operator, solver, thresholding function and
problem exported by PyLops, together with what needs to be proved about each
and how far along it is. `pytests/test_formal_inventory.py` keeps the
inventory complete and enforces the layer rules.

## Building

Install [elan](https://github.com/leanprover/elan), then run from this folder:

```bash
lake exe cache get
lake build
lake env lean AxiomCheck.lean
```

The first command downloads a prebuilt Mathlib, which saves hours of
compilation. The last one prints the axioms each main theorem depends on: it
should list only `propext`, `Classical.choice` and `Quot.sound`. A `sorryAx`
in that list means a proof is unfinished.
