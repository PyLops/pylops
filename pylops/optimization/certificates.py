r"""
Optimality certificates
=======================

A-posteriori certificates of optimality for the convex problems solved by
PyLops' sparsity-promoting solvers. A certificate is computed from a candidate
solution alone (plus one application of the operator and of its adjoint), so it
does not rely on the internals of the solver that produced the candidate: the
same check applies to the output of :class:`pylops.optimization.cls_sparsity.ISTA`,
:class:`pylops.optimization.cls_sparsity.FISTA`, or any other solver, on any
backend supported by :func:`pylops.utils.backend.get_array_module`.

The mathematical statements behind these certificates are proved in Lean 4 in
the ``formal/`` folder of the PyLops repository (see ``formal/README.md``).

"""

__all__ = [
    "lasso_dualitygap",
]

from typing import TYPE_CHECKING

from pylops.utils.backend import get_array_module
from pylops.utils.typing import NDArray

if TYPE_CHECKING:
    from pylops.linearoperator import LinearOperator


def lasso_dualitygap(
    Op: "LinearOperator",
    y: NDArray,
    x: NDArray,
    eps: float,
) -> tuple[float, float, float]:
    r"""Duality gap of the L1-regularized least-squares problem.

    Compute an upper bound on the suboptimality of a candidate solution
    :math:`\mathbf{x}` of the problem solved by ISTA and FISTA

    .. math::
        J(\mathbf{x}) = \|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_2^2 +
            \epsilon \|\mathbf{x}\|_1.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator of size :math:`[N \times M]`
    y : :obj:`numpy.ndarray`
        Data of size :math:`[N \times 1]` or :math:`[N \times R]`
    x : :obj:`numpy.ndarray`
        Candidate solution of size :math:`[M \times 1]` or :math:`[M \times R]`
    eps : :obj:`float`
        Sparsity damping (same as in
        :func:`pylops.optimization.sparsity.ista`)

    Returns
    -------
    gap : :obj:`float`
        Duality gap :math:`J(\mathbf{x}) - D(\mathbf{u})`. For every
        :math:`\mathbf{x}^*`, :math:`J(\mathbf{x}) - J(\mathbf{x}^*) \le`
        ``gap``.
    primal : :obj:`float`
        Primal objective :math:`J(\mathbf{x})`
    dual : :obj:`float`
        Dual objective :math:`D(\mathbf{u})`

    Raises
    ------
    ValueError
        If ``eps`` is negative

    Notes
    -----
    Let :math:`\mathbf{r} = \mathbf{y} - \mathbf{Op}\,\mathbf{x}` be the
    residual. The dual variable is the scaled residual

    .. math::
        \mathbf{u} = s\,\mathbf{r}, \quad
        s = \min\left(1, \frac{\epsilon / 2}
        {\|\mathbf{Op}^H \mathbf{r}\|_\infty}\right),

    which satisfies the dual feasibility condition
    :math:`\|\mathbf{Op}^H \mathbf{u}\|_\infty \le \epsilon / 2` by
    construction. The dual objective is

    .. math::
        D(\mathbf{u}) = \|\mathbf{y}\|_2^2 - \|\mathbf{y} - \mathbf{u}\|_2^2.

    Weak duality, :math:`D(\mathbf{u}) \le J(\mathbf{x}^*)` for every feasible
    :math:`\mathbf{u}` and every :math:`\mathbf{x}^*`, gives the bound
    :math:`J(\mathbf{x}) - J(\mathbf{x}^*) \le J(\mathbf{x}) - D(\mathbf{u})`.
    The gap is zero if and only if :math:`\mathbf{x}` is a minimizer.

    Two consequences are useful in practice:

    - the gap can never be negative. A negative value (beyond rounding error)
      proves that ``Op.rmatvec`` is not the adjoint of ``Op.matvec``, which is
      the main hypothesis of the bound. The converse does not hold: a wrong
      adjoint does not necessarily produce a negative gap, so this is not a
      substitute for :func:`pylops.utils.dottest`;
    - the bound is stated over exact real numbers. In floating point, treat a
      gap of the order of the rounding error of :math:`\|\mathbf{y}\|_2^2` as
      zero.

    For complex-valued operators, :math:`\|\mathbf{x}\|_1` is the sum of the
    moduli of the elements of :math:`\mathbf{x}` and the same bound holds.

    """
    if eps < 0:
        msg = f"`eps` must be non-negative, got {eps}"
        raise ValueError(msg)
    ncp = get_array_module(x)

    # choose matvec/rmatvec or matmat/rmatmat based on the number of columns
    if y.ndim > 1 and y.shape[1] > 1:
        Opmatvec, Oprmatvec = Op.matmat, Op.rmatmat
    else:
        Opmatvec, Oprmatvec = Op.matvec, Op.rmatvec

    # primal objective
    res = y - Opmatvec(x)
    resnorm2 = float(ncp.sum(ncp.abs(res) ** 2))
    xnorm1 = float(ncp.sum(ncp.abs(x)))
    primal = resnorm2 + eps * xnorm1

    # dual-feasible scaled residual
    tau = eps / 2.0
    gradmax = float(ncp.max(ncp.abs(Oprmatvec(res))))
    scale = 1.0 if gradmax <= tau else tau / gradmax

    # dual objective
    ynorm2 = float(ncp.sum(ncp.abs(y) ** 2))
    ymunorm2 = float(ncp.sum(ncp.abs(y - scale * res) ** 2))
    dual = ynorm2 - ymunorm2

    return primal - dual, primal, dual
