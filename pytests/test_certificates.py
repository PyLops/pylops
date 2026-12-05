import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np

    backend = "cupy"
else:
    import numpy as np

    backend = "numpy"
import pytest

from pylops import LinearOperator
from pylops.basicoperators import MatrixMult
from pylops.optimization.callback import DualityGapCallback
from pylops.optimization.certificates import lasso_dualitygap
from pylops.optimization.cls_sparsity import FISTA, ISTA
from pylops.optimization.sparsity import fista, ista
from pylops.signalprocessing import Convolve1D

# These tests check the problem-level properties proved in
# formal/PylopsFormal/Problems/Lasso.lean, which hold for any operator whose
# rmatvec is the adjoint of its matvec. That operator obligation is not tested
# here: it is checked once per operator in its own test file (e.g., the
# dot-tests in test_basicoperators.py and test_convolve.py). The operators
# below are only fixtures.
par1 = {
    "op": "matrix",
    "ny": 15,
    "nx": 20,
    "nrhs": 1,
    "eps": 1e-2,
    "imag": 0,
    "dtype": "float64",
}  # real, underdetermined matrix
par1j = {
    "op": "matrix",
    "ny": 15,
    "nx": 20,
    "nrhs": 1,
    "eps": 1e-2,
    "imag": 1j,
    "dtype": "complex128",
}  # complex, underdetermined matrix
par2 = {
    "op": "matrix",
    "ny": 15,
    "nx": 20,
    "nrhs": 3,
    "eps": 1e-2,
    "imag": 0,
    "dtype": "float64",
}  # real, underdetermined matrix, multiple right-hand sides
par3 = {
    "op": "convolve",
    "ny": 61,
    "nx": 61,
    "nh": 21,
    "nrhs": 1,
    "eps": 5e-1,
    "imag": 0,
    "dtype": "float64",
}  # real, 1d convolution

# number of random candidate solutions used to probe the certificate
nrand = 50
# relative tolerance (wrt ||y||^2) to account for rounding errors
rtol = 1e-10

np.random.seed(10)


def _operator_and_data(par):
    """Create operator, sparse model, and data for a parameter set"""
    if par["op"] == "matrix":
        A = np.random.normal(0.0, 1.0, (par["ny"], par["nx"])) + par[
            "imag"
        ] * np.random.normal(0.0, 1.0, (par["ny"], par["nx"]))
        Op = MatrixMult(A.astype(par["dtype"]), dtype=par["dtype"])
    else:
        h = np.random.normal(0.0, 1.0, par["nh"])
        Op = Convolve1D(
            par["nx"],
            h=h.astype(par["dtype"]),
            offset=par["nh"] // 2,
            dtype=par["dtype"],
        )
    shape = (par["nx"],) if par["nrhs"] == 1 else (par["nx"], par["nrhs"])
    x = np.random.normal(0.0, 1.0, shape) + par["imag"] * np.random.normal(
        0.0, 1.0, shape
    )
    x[np.random.uniform(0.0, 1.0, shape) < 0.8] = 0.0
    x = x.astype(par["dtype"])
    y = Op.matmat(x) if par["nrhs"] > 1 else Op.matvec(x)
    return Op, x, y


def _random_model(par):
    """Create a random (non-sparse) candidate solution"""
    shape = (par["nx"],) if par["nrhs"] == 1 else (par["nx"], par["nrhs"])
    return (
        np.random.normal(0.0, 1.0, shape)
        + par["imag"] * np.random.normal(0.0, 1.0, shape)
    ).astype(par["dtype"])


def _atol(y):
    """Absolute tolerance on the gap, accounting for rounding errors"""
    return rtol * float(np.sum(np.abs(y) ** 2))


class _ScaledAdjoint(LinearOperator):
    """Operator whose adjoint is wrongly scaled by ``scale``"""

    def __init__(self, Op, scale):
        self.Op = Op
        self.scale = scale
        super().__init__(dtype=Op.dtype, shape=Op.shape)

    def _matvec(self, x):
        return self.Op.matvec(x)

    def _rmatvec(self, x):
        return self.scale * self.Op.rmatvec(x)


@pytest.mark.parametrize("par", [(par1)])
def test_lasso_dualitygap_negativeeps(par):
    """Check error is raised if eps is negative"""
    Op, x, y = _operator_and_data(par)
    with pytest.raises(ValueError, match="must be non-negative"):
        _ = lasso_dualitygap(Op, y, x, -par["eps"])


@pytest.mark.parametrize("par", [(par1)])
@pytest.mark.parametrize("solver", [ista, fista])
def test_certtol_invalid(par, solver):
    """Check error is raised if certtol is used with an unsupported problem"""
    Op, _, y = _operator_and_data(par)
    with pytest.raises(ValueError, match="can only be used"):
        _ = solver(Op, y, niter=10, eps=par["eps"], threshkind="hard", certtol=1e-6)


@pytest.mark.parametrize("par", [(par1), (par1j), (par2), (par3)])
def test_lasso_dualitygap_weakduality(par):
    """Duality gap is non-negative for any candidate solution (weak duality)"""
    Op, _, y = _operator_and_data(par)
    for _ in range(nrand):
        gap, primal, dual = lasso_dualitygap(Op, y, _random_model(par), par["eps"])
        assert gap >= -_atol(y)
        assert gap == pytest.approx(primal - dual)


@pytest.mark.parametrize("par", [(par1), (par1j), (par3)])
def test_lasso_dualitygap_bound(par):
    """Duality gap bounds the suboptimality of any candidate solution"""
    Op, _, y = _operator_and_data(par)
    xopt = fista(Op, y, niter=20000, eps=par["eps"], tol=0.0, certtol=_atol(y))[0]
    gapopt, Jopt, _ = lasso_dualitygap(Op, y, xopt, par["eps"])
    assert gapopt <= _atol(y)

    for _ in range(nrand):
        gap, J, _ = lasso_dualitygap(Op, y, _random_model(par), par["eps"])
        assert J - Jopt <= gap + _atol(y)


@pytest.mark.parametrize("par", [(par1), (par1j), (par3)])
def test_lasso_dualitygap_zerosolution(par):
    """Duality gap is zero at the analytic solution x=0 obtained for
    eps >= 2 ||Op^H y||_inf, and positive elsewhere"""
    Op, _, y = _operator_and_data(par)
    eps = 2.5 * float(np.max(np.abs(Op.rmatvec(y))))
    x0 = np.zeros(par["nx"], dtype=par["dtype"])
    assert abs(lasso_dualitygap(Op, y, x0, eps)[0]) <= _atol(y)
    assert lasso_dualitygap(Op, y, _random_model(par), eps)[0] > _atol(y)


@pytest.mark.parametrize("par", [(par1), (par1j), (par3)])
def test_lasso_dualitygap_brokenadjoint(par):
    """Duality gap becomes negative for an operator whose adjoint is
    wrongly scaled, when probed along x = c Op^H y"""
    Op, _, y = _operator_and_data(par)
    Opbroken = _ScaledAdjoint(Op, 1e-6)
    eps = 1e-3 * float(np.max(np.abs(Op.rmatvec(y))))
    x = Op.rmatvec(y)
    x *= 1e-2 * float(np.sum(np.abs(y) ** 2) / np.sum(np.abs(Op.matvec(x)) ** 2))
    assert lasso_dualitygap(Op, y, x, eps)[0] >= -_atol(y)
    assert lasso_dualitygap(Opbroken, y, x, eps)[0] < -_atol(y)


@pytest.mark.parametrize("par", [(par1), (par1j), (par2), (par3)])
@pytest.mark.parametrize("solver", [ista, fista])
def test_certtol(par, solver):
    """Solver stops with a certified solution when certtol is provided"""
    Op, _, y = _operator_and_data(par)
    niter = 50000
    certtol = 1e-6 * float(np.sum(np.abs(y) ** 2))
    x, iiter, _ = solver(Op, y, niter=niter, eps=par["eps"], tol=0.0, certtol=certtol)
    assert iiter < niter
    assert lasso_dualitygap(Op, y, x, par["eps"])[0] <= certtol


@pytest.mark.parametrize("par", [(par1), (par3)])
@pytest.mark.parametrize("Solver", [ISTA, FISTA])
def test_DualityGapCallback(par, Solver):
    """DualityGapCallback stores the gap every given number of steps
    without stopping the solver when certtol is not provided"""
    Op, _, y = _operator_and_data(par)
    niter, every = 40, 5
    cb = DualityGapCallback(par["eps"], every=every)
    x, iiter, _ = Solver(Op, callbacks=[cb]).solve(
        y, niter=niter, eps=par["eps"], tol=0.0
    )
    assert iiter == niter
    assert cb.iiter == list(range(every, niter + 1, every))
    assert cb.gap[-1] == pytest.approx(lasso_dualitygap(Op, y, x, par["eps"])[0])
    assert all(gap >= -_atol(y) for gap in cb.gap)
