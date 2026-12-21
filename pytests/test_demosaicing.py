import os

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

from pylops.signalprocessing import Demosaicing
from pylops.utils import dottest

par1 = {"ny": 20, "nx": 16, "imag": 0, "dtype": "float64"}  # even, real
par1j = {"ny": 20, "nx": 16, "imag": 1j, "dtype": "complex128"}  # even, complex
par2 = {"ny": 21, "nx": 15, "imag": 0, "dtype": "float32"}  # odd, real

patterns = ["RGGB", "BGGR", "GRBG", "GBRG"]


def test_Demosaicing_wrong_dims():
    """Check error is raised if dims does not contain 2 elements"""
    with pytest.raises(ValueError, match="dims must contain 2 elements"):
        Demosaicing((3, 10, 10))


def test_Demosaicing_wrong_pattern():
    """Check error is raised if pattern is not supported"""
    with pytest.raises(ValueError, match="pattern must be one of"):
        Demosaicing((10, 10), pattern="unknown")


@pytest.mark.parametrize("par", [(par1), (par1j), (par2)])
@pytest.mark.parametrize("pattern", patterns)
def test_Demosaicing(par, pattern):
    """Dot-test and adjoint for Demosaicing operator"""
    Dop = Demosaicing((par["ny"], par["nx"]), pattern=pattern, dtype=par["dtype"])
    assert dottest(
        Dop,
        par["ny"] * par["nx"],
        3 * par["ny"] * par["nx"],
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-3 if par["dtype"] == "float32" else 1e-6,
        backend=backend,
    )

    # exactly one colour per pixel
    assert npp.all(npp.asarray(Dop.mask).sum(axis=0) == 1)

    # adjoint of the forward is a projection onto the sampled colours
    x = np.random.normal(0, 1, (3, par["ny"], par["nx"])).astype(par["dtype"]) + par[
        "imag"
    ] * np.random.normal(0, 1, (3, par["ny"], par["nx"])).astype(par["dtype"])
    y = Dop @ x.ravel()
    xadj = (Dop.H @ y).reshape(Dop.dims)
    assert_array_almost_equal(xadj, x * np.asarray(Dop.mask), decimal=5)


@pytest.mark.parametrize("par", [(par1)])
def test_Demosaicing_RGGB_layout(par):
    """Check colours sampled by an RGGB pattern"""
    Dop = Demosaicing((par["ny"], par["nx"]), pattern="RGGB", dtype=par["dtype"])
    x = np.zeros((3, par["ny"], par["nx"]), dtype=par["dtype"])
    x[0], x[1], x[2] = 1.0, 2.0, 3.0
    y = (Dop @ x.ravel()).reshape(par["ny"], par["nx"])
    assert_array_almost_equal(y[0::2, 0::2], 1.0 * np.ones_like(y[0::2, 0::2]))
    assert_array_almost_equal(y[0::2, 1::2], 2.0 * np.ones_like(y[0::2, 1::2]))
    assert_array_almost_equal(y[1::2, 0::2], 2.0 * np.ones_like(y[1::2, 0::2]))
    assert_array_almost_equal(y[1::2, 1::2], 3.0 * np.ones_like(y[1::2, 1::2]))
