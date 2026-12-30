import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np

    backend = "cupy"
else:
    import numpy as np

    backend = "numpy"
import numpy as npp
import pytest
from numpy.testing import assert_almost_equal

from pylops.basicoperators import Identity, MatrixMult
from pylops.utils.backend import to_numpy

SAMPLERS = ["gaussian", "rayleigh", "rademacher", "unitvector"]
DTYPES = ["float32", "float64"]
pars_hutchinson = [
    {"n": 100, "dtype": dtype, "sampler": sampler}
    for dtype in DTYPES
    for sampler in SAMPLERS
]

pars_hutchpp = [
    {"n": 100, "dtype": dtype, "sampler": sampler}
    for dtype in DTYPES
    for sampler in SAMPLERS[:-1]
]

pars_hutchpp_complex = [
    {"n": 100, "dtype": dtype, "sampler": sampler}
    for dtype in ["complex64", "complex128"]
    for sampler in SAMPLERS[:-1]
]

pars_rayleigh_identity = [
    {"n": 4, "neval": 10, "batch_size": 4, "dtype": dtype} for dtype in DTYPES
]


@pytest.mark.parametrize("par", pars_rayleigh_identity)
def test_rayleigh_trace_identity(par):
    """Each normalized probe gives the exact trace of the identity."""
    op = Identity(par["n"], dtype=par["dtype"])
    trace = op.trace(
        neval=par["neval"],
        batch_size=par["batch_size"],
        method="hutchinson",
        sampler="rayleigh",
        backend=backend,
    )
    npp.testing.assert_allclose(to_numpy(trace), par["n"], rtol=1e-6)


@pytest.mark.parametrize("par", pars_hutchinson)
def test_trace_hutchison(par):
    """Test Hutchinson estimator."""
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    A = np.random.randn(n, n).astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))
    assert type(trace_true) == npp.dtype(dtype)

    trace_expl = Aop.trace(backend=backend)
    assert to_numpy(trace_expl).dtype == np.dtype(dtype)
    assert_almost_equal(trace_true, trace_expl, decimal=5)

    # Hutchinson
    trace_est = Aop.trace(
        neval=10 * n,
        batch_size=n + 1,
        method="hutchinson",
        sampler=sampler,
        backend=backend,
    )
    assert to_numpy(trace_est).dtype == np.dtype(dtype)
    decimal = 5 if sampler == "unitvector" else -1
    assert_almost_equal(trace_true, trace_est, decimal=decimal)


@pytest.mark.parametrize("par", pars_hutchpp)
def test_trace_hutchpp(par):
    """Test Hutch++ estimator."""
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    A = np.random.randn(n, n).astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))
    assert type(trace_true) == npp.dtype(dtype)

    trace_expl = Aop.trace(backend=backend)
    assert to_numpy(trace_expl).dtype == npp.dtype(dtype)
    assert_almost_equal(trace_true, trace_expl, decimal=5)

    # Hutch++
    trace_est = Aop.trace(
        neval=10 * n,
        method="hutch++",
        sampler=sampler,
        backend=backend,
    )
    assert to_numpy(trace_est).dtype == npp.dtype(dtype)
    assert_almost_equal(trace_true, trace_est, decimal=5)


@pytest.mark.parametrize("par", pars_hutchpp_complex)
def test_trace_hutchpp_complex(par):
    """Test Hutch++ estimator with complex-valued operators."""
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    A = (np.random.randn(n, n) + 1j * np.random.randn(n, n)).astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))

    # The sketch spans the full space here, so only roundoff remains
    trace_est = Aop.trace(
        neval=10 * n,
        method="hutch++",
        sampler=sampler,
        backend=backend,
    )
    assert to_numpy(trace_est).dtype == npp.dtype(dtype)
    npp.testing.assert_allclose(to_numpy(trace_est), trace_true, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("par", pars_hutchpp)
def test_trace_nahutchpp(par):
    """Test NA-Hutch++ estimator."""
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    A = np.random.randn(n, n).astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))
    assert type(trace_true) == npp.dtype(dtype)

    trace_expl = Aop.trace(backend=backend)
    assert to_numpy(trace_expl).dtype == npp.dtype(dtype)
    assert_almost_equal(trace_true, trace_expl, decimal=5)

    # NA-Hutch++
    trace_est = Aop.trace(
        neval=10 * n,
        method="na-hutch++",
        sampler=sampler,
        backend=backend,
    )
    assert to_numpy(trace_est).dtype == npp.dtype(dtype)
    # Both sketches span the full space here, so only roundoff remains. The
    # default-rcond pinv of the overcomplete sketch is BLAS-sensitive
    # (MKL and OpenBLAS differ by up to ~2e-2 here), so keep the tolerance
    # loose enough for all backends.
    npp.testing.assert_allclose(to_numpy(trace_est), trace_true, rtol=1e-2, atol=2e-2)
