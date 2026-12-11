.. _formal:

|:white_check_mark:| Formal verification
#########################################

Some of the mathematics behind PyLops operators and solvers is proved in
`Lean 4 <https://lean-lang.org>`_, a programming language and proof assistant,
using its mathematical library `Mathlib <https://leanprover-community.github.io>`_.
The proofs live in the ``formal/`` folder of the repository. They are checked
in continuous integration, but they are not part of the ``pylops`` package.

This page explains what is proved, how the proofs relate to the Python code,
and how to contribute new ones.

Proofs
******

Proofs are written over exact numbers and abstract Hilbert spaces, not over
NumPy arrays. In practice, this means:

* A proved statement holds on every backend (NumPy, CuPy, JAX, MPI), as long as
  the operator involved is linear and its ``rmatvec`` is the adjoint of its
  ``matvec``.
* Floating-point rounding is not covered.

Proofs currently available:

.. list-table::
   :header-rows: 1
   :widths: 20 35 55

   * - Lean module
     - PyLops object
     - Statement
   * - ``Problems/Lasso.lean``
     - :func:`pylops.optimization.certificates.lasso_dualitygap`
     - The gap it returns bounds the suboptimality of any candidate solution
       of :math:`\|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_2^2 + \epsilon \|\mathbf{x}\|_1`.
   * - ``Prox/SoftThreshold.lean``
     - Soft thresholding in :class:`pylops.optimization.cls_sparsity.ISTA`
     - It minimizes :math:`\frac{1}{2}\|\mathbf{z} - \mathbf{v}\|_2^2 + \tau \|\mathbf{z}\|_1`
       (real case).

The certificate can be used at runtime to check any estimate, whichever solver
produced it:

.. code-block:: python

    from pylops.optimization.certificates import lasso_dualitygap

    gap, _, _ = lasso_dualitygap(Op, y, xinv, eps)
    # J(xinv) - J(x*) <= gap for every minimizer x*

See :class:`pylops.optimization.callback.DualityGapCallback` to track the gap
during iterations, and the ``certtol`` parameter of
:func:`pylops.optimization.sparsity.ista` and
:func:`pylops.optimization.sparsity.fista` to stop once it is small enough.

How the proofs are organized
****************************

A guarantee for "solver S applied to operator A" has two halves:

* the **operator** half: A is a bounded linear map, and its ``rmatvec`` is the
  adjoint of its ``matvec`` (plus family-specific properties, such as being
  an isometry);
* the **solver** half: S does what it claims for *every* operator satisfying
  the operator half.

Each half is proved independently, so verifying :math:`n` operators and
:math:`m` solvers covers all :math:`n \times m` pairs. The Lean library
``PylopsFormal`` is split into layers accordingly:

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Layer
     - Content
     - May import
   * - ``Foundations``
     - Spaces, norms, and the linear operator contract, including the
       adjoint of combinators such as :class:`pylops.VStack` and
       :class:`pylops.BlockDiag`
     - Mathlib only
   * - ``Operators``
     - One file per operator
     - ``Foundations``
   * - ``Prox``
     - Thresholding and proximal maps
     - ``Foundations``
   * - ``Problems``
     - Objectives, optimality conditions and certificates shared by solvers
     - ``Foundations``, ``Prox``
   * - ``Solvers``
     - One file per solver
     - ``Foundations``, ``Prox``, ``Problems``

The key rule is that ``Solvers`` never import ``Operators`` and vice versa.

The inventory
=============
``formal/inventory.toml`` lists every operator, solver, thresholding function and
problem exported by PyLops. Each entry has its obligations, the status of each
obligation, the Lean module where its proofs live (or will live), and its tests.
The statuses are:

* ``todo``: not verified;
* ``tested``: checked numerically in ``pytests/`` (e.g., with
  :func:`pylops.utils.dottest` for the adjoint);
* ``proved``: proved in Lean;
* ``user``: cannot be verified by PyLops (e.g., functions passed to
  :class:`pylops.FunctionOperator`).

``pytests/test_formal_inventory.py`` fails if an exported operator or solver is
missing from the inventory, if a ``proved`` obligation does not point to a
Lean module and to theorems listed in ``formal/AxiomCheck.lean``, or if a Lean
file breaks the layer rules.

Operator verification
*********************
Operator proofs go in ``Operators/<Subpackage>/<Operator>.lean``, mirroring
the PyLops modules:

.. list-table::
   :header-rows: 1

   * - PyLops module
     - Lean folder
   * - ``basicoperators``
     - ``Operators/BasicOperators/``
   * - ``signalprocessing``
     - ``Operators/SignalProcessing/``
   * - ``avo``
     - ``Operators/Avo/``
   * - ``waveeqprocessing``
     - ``Operators/WaveEqProcessing/``
   * - ``medical``
     - ``Operators/Medical/``

For example, :class:`pylops.signalprocessing.Convolve1D` goes in
``Operators/SignalProcessing/Convolve1D.lean``.

Each file models what ``_matvec`` and ``_rmatvec`` compute, index by index, and
proves the obligations listed in the inventory:

* ``adjoint`` (every operator): :math:`\langle \mathbf{A}\mathbf{x}, \mathbf{y}\rangle =
  \langle \mathbf{x}, \mathbf{A}^H\mathbf{y}\rangle`. This is the hypothesis of
  every solver theorem, and the identity that :func:`pylops.utils.dottest`
  checks on random vectors;
* family-specific obligations: ``isometry`` (:math:`\mathbf{A}^H\mathbf{A} = \mathbf{I}`,
  e.g., orthonormal FFT, DCT, orthogonal wavelets), ``coisometry``
  (:math:`\mathbf{A}\mathbf{A}^H = \mathbf{I}`, e.g., :class:`pylops.Restriction`),
  ``tight_frame`` (e.g., :class:`pylops.signalprocessing.UDCT`) or ``self_adjoint``.

Combinators (:class:`pylops.VStack`, :class:`pylops.HStack`, :class:`pylops.Block`,
:class:`pylops.BlockDiag`, :class:`pylops.Kronecker`, sums, products, scaling,
``.H``) do not get files of their own: their adjoint follows from that of their
blocks, and is proved once in ``Foundations``. :class:`pylops.Real`,
:class:`pylops.Imag` and :class:`pylops.Conj` are only real-linear, so their
adjoint is taken with respect to the real inner product.

Solver verification
*******************
Solver proofs go in ``Solvers/<Module>/<Solver>.lean``:

.. list-table::
   :header-rows: 1

   * - PyLops module
     - Lean folder
   * - ``optimization.cls_basic``
     - ``Solvers/Basic/``
   * - ``optimization.cls_leastsquares``
     - ``Solvers/LeastSquares/``
   * - ``optimization.cls_sparsity``
     - ``Solvers/Sparsity/``

Each file models one iteration of the solver (the body of its ``step`` method)
for an abstract operator, and proves the obligations listed in the inventory,
for example:

* ``fixed_point``: fixed points of the iteration are minimizers;
* ``descent``: the objective does not increase, under the step-size condition;
* ``rate``: the convergence rate, e.g., :math:`O(1/k)` for ISTA and
  :math:`O(1/k^2)` for FISTA;
* ``equivalence``: two formulations have the same solution.

Objectives and certificates shared by several solvers belong in ``Problems``.
For example, the duality gap of the lasso problem serves ISTA, FISTA and
SPGL1.

Writing a proof
***************
1. Find the entry in ``formal/inventory.toml``; its ``lean`` field gives the
   module path.
2. Create the file with the same header as Mathlib files: the copyright
   comment, the ``module`` keyword, the imports (as ``public import``), a
   module docstring (``/-! ... -/``) that maps each Lean definition to the
   Python line it models, and ``@[expose] public section``. Import the new
   module in ``formal/PylopsFormal.lean``.
3. Add the main theorems to ``formal/AxiomCheck.lean`` and to the entry's
   ``theorems``, and set the obligation to ``"proved"``.
4. Make sure the hypotheses and conclusions are exercised by tests in
   ``pytests/``.

To build the proofs, install `elan <https://github.com/leanprover/elan>`_ and
run, from the ``formal/`` folder:

.. code-block:: bash

    lake exe cache get   # download prebuilt Mathlib
    lake build
    lake env lean AxiomCheck.lean

``AxiomCheck.lean`` must report only ``propext``, ``Classical.choice`` and
``Quot.sound`` for every theorem. Any ``sorryAx`` means that a proof is
incomplete.
