import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np

    backend = "cupy"
else:
    import numpy as np

    backend = "numpy"
import numpy as npp
import pytest
from numpy.testing import assert_allclose, assert_almost_equal

from pylops.basicoperators import Identity, MatrixMult
from pylops.utils.backend import to_numpy

SAMPLERS = ["gaussian", "rayleigh", "rademacher", "unitvector"]
DTYPES = ["float32", "float64", "complex64", "complex128"]

pars_full_sampled = [
    {
        "n": 100,
        "neval": 1000,
        "dtype": dtype,
        "sampler": sampler,
        "method": method,
    }
    for method in ["hutchinson", "hutch++", "na-hutch++"]
    for dtype in DTYPES
    # unit vectors are only supported by the Hutchinson method
    for sampler in (SAMPLERS if method == "hutchinson" else SAMPLERS[:-1])
]

pars_undersampled = [
    {
        "n": 100,
        "neval": 60,
        "dtype": dtype,
        "sampler": sampler,
        "method": method,
    }
    for method in ["hutchinson", "hutch++", "na-hutch++"]
    for dtype in DTYPES
    for sampler in SAMPLERS[:-1]
]

pars_identity = [
    {"n": 10, "neval": 100, "batch_size": 4, "dtype": dtype} for dtype in DTYPES
]


@pytest.mark.parametrize("par", pars_identity)
@pytest.mark.parametrize("sampler", SAMPLERS[1:-1])
def test_trace_identity(par, sampler):
    """Test estimators with more evaluations than the operator size."""
    op = Identity(par["n"], dtype=par["dtype"])
    trace = op.trace(
        neval=par["neval"],
        batch_size=par["batch_size"],
        method="hutchinson",
        sampler=sampler,
        backend=backend,
    )
    assert_allclose(to_numpy(trace), par["n"], rtol=1e-6)


@pytest.mark.parametrize("par", pars_full_sampled)
def test_trace_full_sampled(par):
    """Test estimators with more evaluations than the operator size."""
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    # Random probes only give an approximate estimate with the Hutchinson method
    method = par["method"]
    approximate = method == "hutchinson" and sampler != "unitvector"

    A = np.random.randn(n, n)
    if npp.issubdtype(dtype, npp.complexfloating):
        A = A + 1j * np.random.randn(n, n)
    if approximate:
        # Shift the diagonal to make the trace large compared to
        # the estimator noise
        A = A + n * np.eye(n)
    A = A.astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))
    assert type(trace_true) == npp.dtype(dtype)

    trace_expl = Aop.trace(backend=backend)
    assert trace_expl.dtype == npp.dtype(dtype)
    assert_allclose(to_numpy(trace_expl), trace_true, rtol=1e-6)

    kwargs = {"batch_size": n + 1} if method == "hutchinson" else {}
    trace_est = Aop.trace(
        neval=par["neval"],
        method=method,
        sampler=sampler,
        backend=backend,
        **kwargs,
    )
    assert trace_est.dtype == npp.dtype(dtype)

    if method == "na-hutch++":
        # Both sketches span the full space here, so only round-off remains. The
        # default-rcond pinv of the over-complete sketch is BLAS-sensitive
        # (MKL and OpenBLAS differ by up to ~2e-2 here), so keep the tolerance
        # loose enough for all backends.
        assert_allclose(to_numpy(trace_est), trace_true, rtol=1e-2, atol=2e-2)
    elif approximate:
        assert_allclose(to_numpy(trace_est), trace_true, rtol=2e-2)
    else:
        assert_almost_equal(trace_true, to_numpy(trace_est), decimal=5)


@pytest.mark.parametrize("par", pars_undersampled)
def test_trace_undersampled(par):
    """Test estimators with fewer evaluations than the operator size.

    Unlike the fully sampled test, the Hutch++ and NA-Hutch++ sketches
    do not span the full space here, so their stochastic correction
    terms contribute significantly to the estimate and are therefore
    verified here.
    """
    n, dtype, sampler = par["n"], par["dtype"], par["sampler"]

    A = np.random.randn(n, n)
    if npp.issubdtype(dtype, npp.complexfloating):
        A = A + 1j * np.random.randn(n, n)
    # Shift the diagonal to make the trace large compared to
    # the estimator noise
    A = (A + n * np.eye(n)).astype(dtype)
    Aop = MatrixMult(A, dtype=dtype)

    trace_true = npp.trace(to_numpy(A))
    trace_est = Aop.trace(
        neval=par["neval"],
        method=par["method"],
        sampler=sampler,
        backend=backend,
    )
    assert trace_est.dtype == npp.dtype(dtype)
    assert_allclose(to_numpy(trace_est), trace_true, rtol=1e-1)
