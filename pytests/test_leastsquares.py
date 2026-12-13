import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np
    from cupy.testing import assert_array_almost_equal

    backend = "cupy"
else:
    import numpy as np
    from numpy.testing import assert_array_almost_equal

    backend = "numpy"
import pytest

from pylops.basicoperators import Diagonal, HStack, Identity, MatrixMult, Smoothing1D
from pylops.optimization.leastsquares import (
    normal_equations_inversion,
    preconditioned_inversion,
    regularized_inversion,
)

par1 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # square real with zero initial guess
par2 = {
    "ny": 11,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # square real with non-zero initial guess
par3 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": False,
    "dtype": "float64",
}  # overdetermined real with zero initial guess
par4 = {
    "ny": 31,
    "nx": 11,
    "imag": 0,
    "x0": True,
    "dtype": "float64",
}  # overdetermined real with non-zero initial guess
par1j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex64",
}  # square complex with zero initial guess
par2j = {
    "ny": 11,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex64",
}  # square complex with non-zero initial guess
par3j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": False,
    "dtype": "complex64",
}  # overdetermined complex with zero initial guess
par4j = {
    "ny": 31,
    "nx": 11,
    "imag": 1j,
    "x0": True,
    "dtype": "complex64",
}  # overdetermined complex with non-zero
# initial guess


@pytest.mark.parametrize(
    "par", [(par1), (par2), (par3), (par4), (par1j), (par2j), (par3j), (par4j)]
)
@pytest.mark.parametrize("preallocate", [False, True])
def test_NormalEquationsInversion(par, preallocate):
    """Solve normal equations in least squares sense"""
    np.random.seed(10)
    G = np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32") + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32")
    Gop = MatrixMult(G, dtype=par["dtype"])

    Reg = MatrixMult(np.eye(par["nx"]), dtype=par["dtype"])
    NReg = MatrixMult(np.eye(par["nx"]), dtype=par["dtype"])
    Weigth = Diagonal(np.ones(par["ny"]), dtype=par["dtype"])
    x = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    x0 = (
        np.random.normal(0, 10, par["nx"])
        + par["imag"] * np.random.normal(0, 10, par["nx"])
        if par["x0"]
        else None
    )
    y = Gop * x

    # normal equations with regularization
    xinv = normal_equations_inversion(
        Gop,
        y,
        [Reg],
        epsI=1e-5,
        epsRs=[1e-8],
        x0=x0,
        engine="pylops",
        **dict(niter=200, tol=1e-10, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)
    # normal equations with weight
    xinv = normal_equations_inversion(
        Gop,
        y,
        None,
        Weight=Weigth,
        epsI=1e-5,
        x0=x0,
        engine="pylops",
        **dict(niter=200, tol=1e-10, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)
    # normal equations with weight and small regularization
    xinv = normal_equations_inversion(
        Gop,
        y,
        [Reg],
        Weight=Weigth,
        epsI=1e-5,
        epsRs=[1e-8],
        x0=x0,
        engine="pylops",
        **dict(niter=200, tol=1e-10, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)
    # normal equations with weight and small normal regularization
    xinv = normal_equations_inversion(
        Gop,
        y,
        [],
        NRegs=[NReg],
        Weight=Weigth,
        epsI=1e-5,
        epsNRs=[1e-8],
        x0=x0,
        engine="pylops",
        **dict(niter=200, tol=1e-10, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_cg_preconditioned_normal_equations(par):
    """Normal-equation inversion forwards the inverse preconditioner."""
    np.random.seed(10)
    diagonal = np.exp(np.random.normal(size=par["nx"]))
    Aop = Diagonal(diagonal)
    M = Diagonal(1.0 / diagonal**2)
    x = np.random.normal(size=par["nx"])
    x0 = np.random.normal(size=par["nx"]) if par["x0"] else None
    xinv = normal_equations_inversion(
        Aop, Aop @ x, [], x0=x0, engine="pylops", M=M, niter=par["nx"], tol=1e-16
    )[0]
    assert_array_almost_equal(xinv, x, decimal=10)


@pytest.mark.parametrize(
    "par", [(par1), (par2), (par3), (par4), (par1j), (par2j), (par3j), (par4j)]
)
@pytest.mark.parametrize("preallocate", [False, True])
def test_RegularizedInversion(par, preallocate):
    """Solve regularized inversion in least squares sense"""
    np.random.seed(10)
    G = np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32") + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32")
    Gop = MatrixMult(G, dtype=par["dtype"])
    Reg = MatrixMult(np.eye(par["nx"]), dtype=par["dtype"])
    Weigth = Diagonal(np.ones(par["ny"]), dtype=par["dtype"])
    x = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    x0 = (
        np.random.normal(0, 10, par["nx"])
        + par["imag"] * np.random.normal(0, 10, par["nx"])
        if par["x0"]
        else None
    )
    y = Gop * x

    # regularized inversion with regularization
    xinv = regularized_inversion(
        Gop,
        y,
        [Reg],
        epsRs=[1e-8],
        x0=x0,
        engine="pylops",
        **dict(damp=0, niter=200, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)
    # regularized inversion with weight
    xinv = regularized_inversion(
        Gop,
        y,
        None,
        Weight=Weigth,
        x0=x0,
        engine="pylops",
        **dict(damp=0, niter=200, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)
    # regularized inversion with regularization
    xinv = regularized_inversion(
        Gop,
        y,
        [Reg],
        Weight=Weigth,
        epsRs=[1e-8],
        x0=x0,
        engine="pylops",
        **dict(damp=0, niter=200, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=3)


@pytest.mark.parametrize(
    "par", [(par1), (par2), (par3), (par4), (par1j), (par2j), (par3j), (par4j)]
)
@pytest.mark.parametrize("preallocate", [False, True])
def test_WeightedInversion(par, preallocate):
    """Compare results for normal equations and regularized inversion
    when used to solve weighted least square inversion
    """
    np.random.seed(10)
    G = np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32") + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32")
    Gop = MatrixMult(G, dtype=par["dtype"])
    w = np.arange(par["ny"])
    w1 = np.sqrt(w)
    Weigth = Diagonal(w, dtype=par["dtype"])
    Weigth1 = Diagonal(w1, dtype=par["dtype"])
    x = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    y = Gop * x

    xne = normal_equations_inversion(
        Gop,
        y,
        None,
        Weight=Weigth,
        engine="pylops",
        **dict(niter=5, tol=1e-10, preallocate=preallocate),
    )[0]
    xreg = regularized_inversion(
        Gop,
        y,
        None,
        Weight=Weigth1,
        engine="pylops",
        **dict(damp=0, niter=5, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(xne, xreg, decimal=3)


@pytest.mark.parametrize(
    "par", [(par1), (par2), (par3), (par4), (par1j), (par2j), (par3j), (par4j)]
)
@pytest.mark.parametrize("preallocate", [False, True])
def test_PreconditionedInversion(par, preallocate):
    """Solve regularized inversion in least squares sense"""
    np.random.seed(10)
    G = np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32") + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype("float32")
    Gop = MatrixMult(G, dtype=par["dtype"])

    Pre = Smoothing1D(nsmooth=5, dims=[par["nx"]], dtype=par["dtype"])
    p = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    x = Pre * p
    x0 = (
        np.random.normal(0, 1, par["nx"])
        + par["imag"] * np.random.normal(0, 1, par["nx"])
        if par["x0"]
        else None
    )
    y = Gop * x

    xinv = preconditioned_inversion(
        Gop,
        y,
        Pre,
        x0=x0,
        engine="pylops",
        **dict(damp=0, niter=800, preallocate=preallocate),
    )[0]
    assert_array_almost_equal(x, xinv, decimal=2)


@pytest.mark.parametrize("par", [(par1)])
@pytest.mark.parametrize("preallocate", [False, True])
def test_skinnyregularization(par, preallocate):
    """Solve inversion with a skinny regularization (rows are smaller than
    the number of elements in the model vector)
    """
    np.random.seed(10)
    d = np.arange(par["nx"] - 1).astype(par["dtype"]) + 1.0
    Dop = Diagonal(d, dtype=par["dtype"])
    Regop = HStack([Identity(par["nx"] // 2), Identity(par["nx"] // 2)])

    x = np.arange(par["nx"] - 1)
    y = Dop * x

    xinv = normal_equations_inversion(
        Dop, y, [Regop], epsRs=[1e-4], engine="pylops", **dict(preallocate=preallocate)
    )[0]
    assert_array_almost_equal(x, xinv, decimal=2)

    xinv = regularized_inversion(
        Dop, y, [Regop], epsRs=[1e-4], engine="pylops", **dict(preallocate=preallocate)
    )[0]
    assert_array_almost_equal(x, xinv, decimal=2)
