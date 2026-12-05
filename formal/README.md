# PyLops formal proofs

Lean 4 proofs of the mathematical statements that PyLops operators and solvers
rely on. Proofs are stated over exact numbers and abstract Hilbert spaces, so
they apply to every backend (NumPy, CuPy, JAX, MPI) that implements an
operator correctly; they do not cover floating-point rounding.

This folder is part of the repository and of the source distribution, but not
of the wheel (`pyproject.toml` only packages `pylops/`).

## Architecture

A guarantee for "solver S applied to operator A" is split into two independent
halves, which meet at a single contract: *A is a bounded linear map and its
`rmatvec` is the adjoint of its `matvec`*.

```
                 Foundations   spaces, norms, the linear-operator contract,
                 /    |    \   adjointness of combinators (VStack, Block, ...)
                /     |     \
        Operators   Prox ── Problems     objectives, optimality, certificates
        (per-op         \     |
        obligations)     Solvers         per-solver guarantees, for ANY operator
```

- **Operators** prove that each concrete operator satisfies the contract (plus
  family-specific properties such as isometry or tight-frame). They never
  import solvers.
- **Problems / Prox / Solvers** assume only the contract. They never import
  operators.
- Combining the two is instantiation, not new work: proving `n` operators and
  `m` solvers covers all `n × m` pairs.

| Folder | Content | Mirrors |
|--------|---------|---------|
| `PylopsFormal/Foundations/` | shared definitions and the operator contract | `pylops/linearoperator.py`, `pylops/utils` |
| `PylopsFormal/Operators/<Subpackage>/` | one file per operator | `pylops/basicoperators`, `pylops/signalprocessing`, ... |
| `PylopsFormal/Prox/` | thresholding / proximal maps | `_*threshold` in `cls_sparsity.py` |
| `PylopsFormal/Problems/` | objectives and certificates shared by solvers | `pylops/optimization/certificates.py` |
| `PylopsFormal/Solvers/<Module>/` | one file per solver | `pylops/optimization/cls_*.py` |

Each folder has a README with its conventions and planned files. The dependency
rules are checked by `pytests/test_formal_inventory.py`.

## Inventory

`inventory.toml` lists every operator, solver, prox and problem exported by
PyLops, the obligations each must satisfy, and their status (`todo`, `tested`,
`proved`, `user`). `pytests/test_formal_inventory.py` fails if:

- an exported operator or solver is missing from the inventory;
- an entry points to a test file that does not exist;
- a `proved` obligation has no Lean module or its theorems are not in
  `AxiomCheck.lean`;
- a Lean file imports a layer it is not allowed to;
- a Lean module is not imported by `PylopsFormal.lean`.

## Link with the Python code

The link is not mechanical. Each Lean file carries a correspondence table
between its definitions and the Python lines they model, and the hypotheses
and conclusions of its theorems are checked as property tests in `pytests/`.
On the operator side, the `adjoint` obligation is the statement that `dottest`
samples; on the solver side, certificates such as
`pylops.optimization.certificates.lasso_dualitygap` check proved bounds at
runtime.

## Building

Install [elan](https://github.com/leanprover/elan), then from this folder:

```bash
lake exe cache get   # download prebuilt Mathlib
lake build
lake env lean AxiomCheck.lean
```

`lake build` must finish without errors, and `AxiomCheck.lean` must list only
`propext`, `Classical.choice` and `Quot.sound` for every theorem: any
`sorryAx` means a proof is incomplete.

## Adding a proof

1. Find the entry in `inventory.toml`; its `lean` field gives the module path.
2. Create the file, with a correspondence table to the Python code in its
   module docstring, and import it in `PylopsFormal.lean`.
3. Add the main theorems to `AxiomCheck.lean` and to the entry's `theorems`,
   and set the obligation to `"proved"`.
4. Make sure the hypotheses and conclusions are exercised by tests in
   `pytests/`.
