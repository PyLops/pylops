import os
from copy import copy

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np
    from cupy.testing import assert_array_almost_equal

    backend = "cupy"
else:
    import numpy as np
    from numpy.testing import assert_array_almost_equal

    backend = "numpy"
import numpy as npp
import pytest

from pylops.basicoperators import (
    FirstDerivative,
    Identity,
    MatrixMult,
    SecondDerivative,
    Smoothing2D,
    VStack,
)
from pylops.optimization.callback import CostToInitialCallback
from pylops.optimization.cls_sparsity import IRLS
from pylops.optimization.sparsity import fista, irls, ista, omp, spgl1, splitbregman

# currently test spgl1 only if numpy<2.0.0 is installed...
np_version = npp.__version__.split(".")

par1 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # square real, zero initial guess
par2 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # square real, non-zero initial guess
par3 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # overdetermined real, zero initial guess
par4 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # overdetermined real, non-zero initial guess
par5 = {
    "ny": 21,
    "nx": 41,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # underdetermined real, non-zero initial guess
par1j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex128",
}  # square complex, zero initial guess
par2j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex128",
}  # square complex, non-zero initial guess
par3j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex128",
}  # overdetermined complex, zero initial guess
par4j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex128",
}  # overdetermined complex, non-zero initial guess
par5j = {
    "ny": 21,
    "nx": 41,
    "imag": 1j,
    "x0": True,
    "dtype": "complex128",
}  # underdetermined complex, non-zero initial guess


def test_IRLS_unknown_kind():
    """Check error is raised if unknown kind is passed"""
    with pytest.raises(NotImplementedError, match="`kind` must be model"):
        _ = irls(Identity(5), np.ones(5), 10, kind="foo")


@pytest.mark.parametrize("par", [(par3), (par4), (par3j), (par4j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_IRLS_data(par, preallocate):
    """Invert problem with outliers using data IRLS"""
    A = npp.random.normal(0, 10, (par["ny"], par["nx"])) + par[
        "imag"
    ] * npp.random.normal(0, 10, (par["ny"], par["nx"]))
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    x0 = (
        np.asarray(
            npp.random.normal(0, 1, par["nx"])
            + par["imag"] * npp.random.normal(0, 1, par["nx"])
        )
        if par["x0"]
        else None
    )
    y = Aop * x

    # add outlier
    y[par["ny"] - 2] *= 5

    # irls inversion
    xinv = irls(
        Aop,
        y,
        x0=x0,
        nouter=10,
        threshR=False,
        epsR=1e-2,
        epsI=0,
        tolIRLS=1e-3,
        kind="data",
        preallocate=preallocate,
    )[0]
    assert_array_almost_equal(x, xinv, decimal=2)


@pytest.mark.parametrize("par", [(par3), (par4), (par3j), (par4j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_IRLS_datamodel(par, preallocate):
    """Invert problem with outliers using data-model IRLS"""
    A = npp.random.normal(0, 10, (par["ny"], par["nx"])) + par[
        "imag"
    ] * npp.random.normal(0, 10, (par["ny"], par["nx"]))
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0

    x0 = (
        np.asarray(
            npp.random.normal(0, 1, par["nx"])
            + par["imag"] * npp.random.normal(0, 1, par["nx"])
        )
        if par["x0"]
        else None
    )
    y = Aop * x

    # add outlier
    y[par["ny"] - 2] *= 5

    # irls inversion
    xinv = irls(
        Aop,
        y,
        x0=x0,
        nouter=10,
        threshR=False,
        epsR=1e-2,
        epsI=0,
        tolIRLS=1e-3,
        kind="datamodel",
        preallocate=preallocate,
    )[0]
    assert_array_almost_equal(x, xinv, decimal=2)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_IRLS_model(par, preallocate):
    """Invert problem with model IRLS"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    maxit = 100
    xinv = irls(
        Aop, y, nouter=maxit, tolIRLS=1e-3, kind="model", preallocate=preallocate
    )[0]
    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
def test_IRLS_model_stopping(par):
    """IRLS model testing stopping criterion rtol (here the class based
    solver is used as cost is not returned by the function based one)"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    maxit = 100
    rtol = 6e-1
    kwargs_solver = dict(iter_lim=5) if backend == "numpy" else dict(niter=5)

    rcallback = CostToInitialCallback(rtol)
    irlssolve = IRLS(
        Aop,
        callbacks=[
            rcallback,
        ],
    )
    irlssolve.setup(y=y, epsI=0.1, tolIRLS=0, kind="model")
    _ = irlssolve.run(
        np.zeros(Aop.shape[1], dtype=Aop.dtype), nouter=maxit, **kwargs_solver
    )
    assert irlssolve.cost[-2] / irlssolve.cost[0] >= rtol
    assert irlssolve.cost[-1] / irlssolve.cost[0] < rtol


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_MP(par, preallocate):
    """Invert problem with MP"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    sigma = 1e-4
    maxit = 100
    xinv, _, _ = omp(
        Aop,
        y,
        maxit,
        niter_inner=0,
        optimal_coeff=True,
        sigma=sigma,
        preallocate=preallocate,
    )
    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_OMP(par, preallocate):
    """Invert problem with OMP"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    sigma = 1e-4
    maxit = 100
    xinv, _, _ = omp(Aop, y, maxit, sigma=sigma, preallocate=preallocate)
    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_OMP_stopping(par, preallocate):
    """OMP testing stopping criterion rtol"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    maxit = 100

    # test CostToInitialCallback callback
    rtol = 1e-2
    _, _, cost = omp(Aop, y, maxit, sigma=0.0, rtol=rtol, preallocate=preallocate)
    assert cost[-2] / cost[0] >= rtol
    assert cost[-1] / cost[0] < rtol

    # test CostToDataCallback callback
    ynorm = np.linalg.norm(y)
    rtol = 1e-2
    _, _, cost = omp(Aop, y, maxit, sigma=0.0, rtol1=rtol, preallocate=preallocate)
    assert cost[-2] / ynorm >= rtol
    assert cost[-1] / ynorm < rtol


@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_unknown_threshkind(solver):
    """Check error is raised if unknown threshkind is passed"""
    with pytest.raises(ValueError, match="`threshkind` must be"):
        _ = solver(Identity(5), np.ones(5), 10, threshkind="foo")


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("nrhs", [None, 2])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_flat_model_nd_data(dtype, preallocate, nrhs, solver):
    """Check that ista/fista can handle nd data with flat models."""
    dims = (4, 5)
    rng = npp.random.default_rng(0)
    values = rng.standard_normal(dims)
    if dtype == "complex128":
        values = values + 1j * rng.standard_normal(dims)
    values = np.asarray(values, dtype=dtype)
    smoothing = Smoothing2D((3, 3), dims, dtype=dtype)
    synthesis = VStack([Identity(dims, dtype=dtype), Identity(dims, dtype=dtype)])
    op = smoothing @ synthesis.H
    data = (smoothing @ values).ravel()
    if nrhs is not None:
        data = np.column_stack([data, 2 * data])

    result, niter, cost = solver(
        op, data, niter=3, eps=0.01, alpha=0.1, preallocate=preallocate
    )

    # Use a shallow operator copy so the original shape metadata stays intact.
    flat_op = copy(op)
    flat_op.dimsd = (op.shape[0],)
    expected, expected_niter, expected_cost = solver(
        flat_op, data, niter=3, eps=0.01, alpha=0.1, preallocate=preallocate
    )
    assert_array_almost_equal(result, expected)
    assert_array_almost_equal(cost, expected_cost)
    assert niter == expected_niter == 3


@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_missing_perc(solver):
    """Check error is raised if perc=None and threshkind is percentile based"""
    with pytest.raises(ValueError, match="Provide a percentile"):
        _ = solver(Identity(5), np.ones(5), 10, perc=None, threshkind="soft-percentile")


@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_adaptive_requires_soft_threshold(solver):
    """Adaptive coefficients need soft thresholding."""
    with pytest.raises(ValueError, match="soft"):
        solver(Identity(5), np.ones(5), alpha=1.0, adaptive=True, threshkind="hard")


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_alpha_too_high(par, solver):
    """Check error is raised or solver is stopped when alpha is chosen
    too high"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    y = Aop * x

    # check that exception is raised
    with pytest.raises(ValueError, match="due to residual increasing"):
        _, _, _ = solver(
            Aop,
            y,
            niter=100,
            eps=0.1,
            alpha=1e5,
            monitorres=True,
            tol=0,
        )

    # check that CostNanInfCallback catches cost=np.inf
    _, _, cost = solver(
        Aop,
        y,
        niter=100,
        eps=0.1,
        alpha=1e5,
        tol=0,
    )
    assert np.isinf(cost[-1])


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize(
    "threshkind",
    ["hard", "soft", "half", "hard-percentile", "soft-percentile", "half-percentile"],
)
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA(par, threshkind, preallocate, solver):
    """Invert problem with ISTA/FISTA"""
    if backend != "numpy" and (threshkind == "hard" or "percentile" in threshkind):
        pytest.skip(f"threshkind={threshkind} only tested with numpy")
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    # Some parameters need to be tuned differently for different problem sizes
    eps = 1.0 if par["ny"] >= par["nx"] else 1.5
    perc = 50 if par["ny"] >= par["nx"] else 30
    maxit = 500

    # Regularization (eps) or percentile (perc) based ISTA and FISTA
    thresh = dict(perc=perc) if "percentile" in threshkind else dict(eps=eps)
    xinv, _, _ = solver(
        Aop,
        y,
        niter=maxit,
        threshkind=threshkind,
        tol=0,
        preallocate=preallocate,
        **thresh,
    )
    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("adaptive_damp", [0.01, 0.1])
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_adaptive(par, adaptive_damp, preallocate, solver):
    """Invert problem with adaptive ISTA/FISTA and check log-sum cost"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    # Some parameters need to be tuned differently for different problem sizes
    eps = 1.0 if par["ny"] >= par["nx"] else 0.5
    maxit = 500

    xinv, _, cost = solver(
        Aop,
        y,
        niter=maxit,
        eps=eps,
        tol=0,
        preallocate=preallocate,
        adaptive=True,
        adaptive_damp=adaptive_damp,
    )
    assert_array_almost_equal(x, xinv, decimal=1)

    # Final reported cost is J = 1/2 ||y - Op x||^2 + eps/2 sum(log(1 + |x| / damp))
    costdata = 0.5 * np.linalg.norm(y - Aop * xinv) ** 2
    costreg = 0.5 * eps * np.sum(np.log1p(np.abs(xinv) / adaptive_damp))
    assert cost[-1] == pytest.approx(float(costdata + costreg))


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("adaptive_damp", [0.01, 0.1])
def test_ISTA_adaptive_cost_decreasing(par, adaptive_damp):
    """Adaptive ISTA (majorize-minimize of log-sum penalty) has decreasing cost"""
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    eps = 1.0 if par["ny"] >= par["nx"] else 2.0
    maxit = 100

    _, _, cost = ista(
        Aop, y, niter=maxit, eps=eps, tol=0, adaptive=True, adaptive_damp=adaptive_damp
    )
    assert npp.all(npp.diff(cost) <= 1e-10 * cost[0])


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("threshkind", ["hard", "soft", "half"])
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_cost(par, threshkind, preallocate, solver):
    """Check reported cost of ISTA/FISTA for each thresholding rule"""
    if backend != "numpy" and threshkind == "hard":
        pytest.skip(f"threshkind={threshkind} only tested with numpy")
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    eps = 0.5
    maxit = 50

    xinv, _, cost = solver(
        Aop,
        y,
        niter=maxit,
        eps=eps,
        tol=0,
        threshkind=threshkind,
        preallocate=preallocate,
    )

    # Final reported cost is J = 1/2 ||y - Op x||^2 + eps/2 ||x||_p
    costdata = 0.5 * np.linalg.norm(y - Aop * xinv) ** 2
    norms = {
        "hard": np.count_nonzero(xinv),
        "soft": np.sum(np.abs(xinv)),
        "half": 0.5 * np.sum(np.sqrt(np.abs(xinv))),
    }
    costreg = 0.5 * eps * norms[threshkind]
    assert cost[-1] == pytest.approx(float(costdata + costreg))


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("threshkind", ["hard", "soft", "half"])
def test_ISTA_cost_decreasing(par, threshkind):
    """ISTA (proximal gradient on J) has decreasing cost for each thresholding rule"""
    if backend != "numpy" and threshkind == "hard":
        pytest.skip(f"threshkind={threshkind} only tested with numpy")
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    eps = 0.5
    maxit = 100

    _, _, cost = ista(Aop, y, niter=maxit, eps=eps, tol=0, threshkind=threshkind)
    assert npp.all(npp.diff(cost) <= 1e-10 * cost[0])


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize(
    "threshkind",
    ["hard", "soft", "half", "hard-percentile", "soft-percentile", "half-percentile"],
)
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_multiplerhs(par, threshkind, preallocate, solver):
    """Invert problem with ISTA/FISTA with multiple RHS"""
    if backend != "numpy" and (threshkind == "hard" or "percentile" in threshkind):
        pytest.skip(f"threshkind={threshkind} only tested with numpy")
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    x = np.outer(x, np.ones(3))
    y = Aop * x

    # Some parameters need to be tuned differently for different problem sizes
    eps = 1.0 if par["ny"] >= par["nx"] else 1.5
    perc = 50 if par["ny"] >= par["nx"] else 30
    maxit = 500

    # Regularization (eps) or percentile (perc) based ISTA and FISTA
    thresh = dict(perc=perc) if "percentile" in threshkind else dict(eps=eps)
    xinv, _, _ = solver(
        Aop,
        y,
        niter=maxit,
        threshkind=threshkind,
        tol=0,
        preallocate=preallocate,
        **thresh,
    )
    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1), (par3), (par5), (par1j), (par3j), (par5j)])
@pytest.mark.parametrize("threshkind", ["hard", "soft", "half"])
@pytest.mark.parametrize("preallocate", [False, True])
@pytest.mark.parametrize("solver", [ista, fista])
def test_ISTA_FISTA_stopping(par, threshkind, preallocate, solver):
    """ISTA/FISTA testing stopping criterion rtol"""
    if backend != "numpy" and threshkind == "hard":
        pytest.skip(f"threshkind={threshkind} only tested with numpy")
    A = npp.random.randn(par["ny"], par["nx"]) + par["imag"] * npp.random.randn(
        par["ny"], par["nx"]
    )
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1.0 + par["imag"] * 1.0
    x[3] = 1.0 + par["imag"] * 1.0
    x[par["nx"] - 4] = -1.0 - par["imag"] * 1.0
    y = Aop * x

    eps = 0.5
    maxit = 500
    rtol = 5e-1

    # Regularization based ISTA and FISTA
    _, _, cost = solver(
        Aop,
        y,
        niter=maxit,
        eps=eps,
        threshkind=threshkind,
        tol=0.0,
        rtol=rtol,
        preallocate=preallocate,
    )
    assert cost[-2] / cost[0] >= rtol
    assert cost[-1] / cost[0] < rtol


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.parametrize(
    "par", [(par1), (par2), (par3), (par4), (par5), (par1j), (par3j)]
)
def test_SPGL1(par):
    """Invert problem with SPGL1"""
    A = npp.random.normal(0, 10, (par["ny"], par["nx"])) + par[
        "imag"
    ] * npp.random.normal(0, 10, (par["ny"], par["nx"]))
    Aop = MatrixMult(np.asarray(A), dtype=par["dtype"])

    x = np.zeros(par["nx"]) + par["imag"] * np.zeros(par["nx"])
    x[par["nx"] // 2] = 1
    x[3] = 1
    x[par["nx"] - 4] = -1

    x0 = (
        np.random.normal(0, 10, par["nx"])
        + par["imag"] * np.random.normal(0, 10, par["nx"])
        if par["x0"]
        else None
    )
    y = Aop * x
    xinv = spgl1(Aop, y, x0=x0, iter_lim=5000)[0]

    assert_array_almost_equal(x, xinv, decimal=1)


@pytest.mark.parametrize("par", [(par1)])
def test_SplitBregman_lambdaRL1s_wrong(par):
    """Check errors for lambdaRL1s with wrong number of elements or values"""
    nx = 3 * par["nx"]
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)
    y = np.ones(nx)

    with pytest.raises(ValueError, match="same number of elements"):
        splitbregman(Iop, y, [Dop], epsRL1s=[0.3], lambdaRL1s=[0.3, 0.3])
    with pytest.raises(ValueError, match="strictly positive"):
        splitbregman(Iop, y, [Dop], epsRL1s=[0.3], lambdaRL1s=[0.0])


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_SplitBregman(par, preallocate):
    """Invert denoise problem with SplitBregman"""
    # need enough samples for TV regularization to be effective
    nx = 3 * par["nx"]
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)

    x = np.zeros(nx)
    x[: nx // 2] = 10
    x[nx // 2 : 3 * nx // 4] = -5
    n = np.random.normal(0, 1, nx)
    y = x + n
    mu = 0.05
    lamda = 0.3
    niter_end = 50
    niter_in = 3

    x0 = np.ones(nx)
    kwargs_solver = (
        dict(iter_lim=5, damp=1e-3) if backend == "numpy" else dict(niter=5, damp=1e-3)
    )

    xinv, _, _ = splitbregman(
        Iop,
        y,
        [Dop],
        niter_outer=niter_end,
        niter_inner=niter_in,
        mu=mu,
        epsRL1s=[lamda],
        tol=1e-4,
        tau=1,
        x0=x0 if par["x0"] else None,
        restart=False,
        preallocate=preallocate,
        **kwargs_solver,
    )
    assert (np.linalg.norm(x - xinv) / np.linalg.norm(x)) < 1e-1


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_SplitBregman_tol0(par):
    """Run SplitBregman with tol=0 and check that all outer iterations are run"""
    nx = 3 * par["nx"]
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)

    x = np.zeros(nx)
    x[: nx // 2] = 10
    x[nx // 2 : 3 * nx // 4] = -5
    y = x + np.random.normal(0, 1, nx)
    niter_end = 10

    kwargs_solver = (
        dict(iter_lim=5, damp=1e-3) if backend == "numpy" else dict(niter=5, damp=1e-3)
    )
    xinv, iiter, cost = splitbregman(
        Iop,
        y,
        [Dop],
        niter_outer=niter_end,
        niter_inner=3,
        mu=0.05,
        epsRL1s=[0.3],
        tol=0.0,
        **kwargs_solver,
    )
    assert iiter == niter_end
    assert len(cost) == niter_end
    assert np.linalg.norm(xinv) > 0


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_SplitBregman_cost(par):
    """Check that SplitBregman cost matches the documented cost function"""
    nx = 3 * par["nx"]
    Iop = Identity(nx)
    D1op = FirstDerivative(nx, edge=True)
    D2op = SecondDerivative(nx, edge=True)

    x = np.zeros(nx)
    x[: nx // 2] = 10
    x[nx // 2 : 3 * nx // 4] = -5
    y = x + np.random.normal(0, 1, nx)
    yreg = np.random.normal(0, 1, nx)
    mu, epsRL1, epsRL2 = 0.5, 0.3, 0.7

    kwargs_solver = (
        dict(iter_lim=5, damp=1e-3) if backend == "numpy" else dict(niter=5, damp=1e-3)
    )
    xinv, _, cost = splitbregman(
        Iop,
        y,
        [D1op],
        RegsL2=[D2op],
        dataregsL2=[yreg],
        niter_outer=1,
        niter_inner=3,
        mu=mu,
        epsRL1s=[epsRL1],
        epsRL2s=[epsRL2],
        **kwargs_solver,
    )
    J = (
        mu / 2 * np.linalg.norm(y - Iop @ xinv) ** 2
        + epsRL2 / 2 * np.linalg.norm(yreg - D2op @ xinv) ** 2
        + epsRL1**2 * np.linalg.norm(D1op @ xinv, ord=1)
    )
    assert_array_almost_equal(cost[0], J, decimal=6)


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_SplitBregman_lambdaRL1s(par):
    """Check that lambdaRL1s=None is equivalent to lambdaRL1s=epsRL1s"""
    nx = 3 * par["nx"]
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)

    x = np.zeros(nx)
    x[: nx // 2] = 10
    x[nx // 2 : 3 * nx // 4] = -5
    y = x + np.random.normal(0, 1, nx)
    epsRL1 = 1.0

    kwargs_solver = (
        dict(iter_lim=20, damp=0) if backend == "numpy" else dict(niter=20, damp=0)
    )
    kwargs_sb = dict(
        niter_outer=2000, niter_inner=5, mu=1.0, epsRL1s=[epsRL1], tol=1e-10
    )
    xdef = splitbregman(Iop, y, [Dop], **kwargs_sb, **kwargs_solver)[0]
    xeps = splitbregman(
        Iop, y, [Dop], lambdaRL1s=[epsRL1], **kwargs_sb, **kwargs_solver
    )[0]
    assert_array_almost_equal(xdef, xeps, decimal=12)


def test_SplitBregman_kwargs_solver_cgls():
    """Check that CGLS parameters can be passed through kwargs_solver"""
    nx = 10
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)
    y = np.random.normal(size=nx)

    # Compute expected solution with dense solver
    derivative = Dop.todense(backend=backend)
    expected = np.linalg.solve(np.eye(nx) + derivative.T @ derivative, y)

    # Computed solution with SplitBregman using CGLS with tight inner tolerance
    # to ensure full convergence to the expected solution.
    result, _, _ = splitbregman(
        Iop,
        y,
        [Dop],
        niter_outer=1,
        niter_inner=1,
        mu=1.0,
        epsRL1s=[1.0],
        tol=1e-10,
        engine="pylops",
        damp=0,
        kwargs_solver=dict(niter=100, tol=1e-14, rtol=0.0, rtol1=0.0),
    )
    assert_array_almost_equal(result, expected, decimal=6)


@pytest.mark.parametrize("rtol,rtol1", [(0.99, 0.0), (0.0, 0.99)])
def test_SplitBregman_inner_relative_tolerance(rtol, rtol1):
    """Check that rtol/rtol1 do not leak into the inner CGLS solver."""
    nx = 10
    Iop = Identity(nx)
    Dop = FirstDerivative(nx, edge=True)
    y = np.linspace(-1.0, 1.0, nx)

    # CGLS rtol/rtol1 are left at their defaults: if the outer ones leaked,
    # CGLS would stop early and the solutions below would differ
    kwargs = dict(
        niter_outer=1,
        niter_inner=1,
        epsRL1s=[0.2],
        tol=0.0,
        engine="pylops",
        kwargs_solver=dict(niter=20, tol=1e-14),
    )
    xref, _, _ = splitbregman(Iop, y, [Dop], **kwargs)
    x, _, _ = splitbregman(Iop, y, [Dop], rtol=rtol, rtol1=rtol1, **kwargs)
    assert_array_almost_equal(x, xref, decimal=10)
