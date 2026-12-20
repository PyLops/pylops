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

from pylops.optimization.basic import lsqr
from pylops.signalprocessing import Fredholm1
from pylops.utils import dottest

par1 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 5,
    "usematmul": True,
    "saveGt": True,
    "imag": 0,
    "dtype": "float32",
}  # real, saved Gt
par2 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 5,
    "usematmul": True,
    "saveGt": False,
    "imag": 0,
    "dtype": "float32",
}  # real, unsaved Gt
par3 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 5,
    "usematmul": False,
    "saveGt": True,
    "imag": 1j,
    "dtype": "complex64",
}  # complex, saved Gt
par4 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 5,
    "usematmul": False,
    "saveGt": False,
    "imag": 1j,
    "dtype": "complex64",
}  # complex, unsaved Gt
par5 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 1,
    "usematmul": True,
    "saveGt": True,
    "imag": 0,
    "dtype": "float32",
}  # real, saved Gt, nz=1
par6 = {
    "nsl": 3,
    "ny": 4,
    "nx": 6,
    "nz": 1,
    "usematmul": True,
    "saveGt": False,
    "imag": 0,
    "dtype": "float32",
}  # real, unsaved Gt, nz=1
par7 = {
    "nsl": 3,
    "ny": 6,
    "nx": 1,
    "nz": 1,
    "usematmul": True,
    "saveGt": True,
    "imag": 0,
    "dtype": "float32",
}  # real, saved Gt, nx=nz=1
par8 = {
    "nsl": 3,
    "ny": 1,
    "nx": 4,
    "nz": 5,
    "usematmul": True,
    "saveGt": False,
    "imag": 1j,
    "dtype": "complex64",
}  # complex, unsaved Gt, ny=1
par9 = {
    "nsl": 3,
    "ny": 1,
    "nx": 4,
    "nz": 1,
    "usematmul": False,
    "saveGt": True,
    "imag": 1j,
    "dtype": "complex64",
}  # complex, saved Gt, ny=nz=1
par10 = {
    "nsl": 3,
    "ny": 6,
    "nx": 1,
    "nz": 5,
    "usematmul": False,
    "saveGt": False,
    "imag": 0,
    "dtype": "float32",
}  # real, unsaved Gt, nx=1
par11 = {
    "nsl": 1,
    "ny": 6,
    "nx": 4,
    "nz": 5,
    "usematmul": False,
    "saveGt": True,
    "imag": 0,
    "dtype": "float32",
}  # real, saved Gt, nsl=1
par12 = {
    "nsl": 1,
    "ny": 6,
    "nx": 4,
    "nz": 5,
    "usematmul": True,
    "saveGt": False,
    "imag": 1j,
    "dtype": "complex64",
}  # complex, unsaved Gt, nsl=1
par13 = {
    "nsl": 1,
    "ny": 4,
    "nx": 4,
    "nz": 4,
    "usematmul": False,
    "saveGt": True,
    "imag": 0,
    "dtype": "float32",
}  # real, saved Gt, nsl=1 and nx=ny=nz


@pytest.mark.parametrize("par", [(par1), (par2), (par3), (par4), (par5), (par6)])
def test_Fredholm1(par):
    """Dot-test and inversion for Fredholm1 operator"""
    dtype = np.empty(0, dtype=par["dtype"]).real.dtype
    shape_F = (par["nsl"], par["nx"], par["ny"])
    shape_x = (par["nsl"], par["ny"], par["nz"])
    F, x = (
        (
            np.random.normal(0, 1, shape) + par["imag"] * np.random.normal(0, 1, shape)
        ).astype(par["dtype"])
        for shape in (shape_F, shape_x)
    )

    Fop = Fredholm1(
        F,
        nz=par["nz"],
        saveGt=par["saveGt"],
        usematmul=par["usematmul"],
        dtype=par["dtype"],
    )
    assert dottest(
        Fop,
        par["nsl"] * par["nx"] * par["nz"],
        par["nsl"] * par["ny"] * par["nz"],
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-4 if dtype == np.float32 else 1e-6,
        backend=backend,
    )

    y = Fop @ x.ravel()
    xadj = Fop.H @ y
    assert y.dtype == Fop.dtype
    assert xadj.dtype == par["dtype"]

    xlsqr = lsqr(
        Fop,
        y,
        x0=np.zeros_like(x).ravel(),
        damp=1e-20,
        niter=30,
        atol=1e-8,
        btol=1e-8,
        show=0,
    )[0]
    xlsqr = xlsqr.reshape(shape_x)
    assert_array_almost_equal(x, xlsqr, decimal=3)


@pytest.mark.parametrize(
    "par",
    [
        (par1),
        (par2),
        (par3),
        (par4),
        (par5),
        (par6),
        (par7),
        (par8),
        (par9),
        (par10),
        (par11),
        (par12),
        (par13),
    ],
)
def test_Fredholm1_einsum(par):
    """Dot-test and comparison of Fredholm1 forward and adjoint with einsum,
    including axes of length one"""
    dtype = np.empty(0, dtype=par["dtype"]).real.dtype
    shape_F = (par["nsl"], par["nx"], par["ny"])
    shape_x = (par["nsl"], par["ny"], par["nz"])
    shape_y = (par["nsl"], par["nx"], par["nz"])
    F, x, y = (
        (
            np.random.normal(0, 1, shape) + par["imag"] * np.random.normal(0, 1, shape)
        ).astype(par["dtype"])
        for shape in (shape_F, shape_x, shape_y)
    )

    Fop = Fredholm1(
        F,
        nz=par["nz"],
        saveGt=par["saveGt"],
        usematmul=par["usematmul"],
        dtype=par["dtype"],
    )
    assert dottest(
        Fop,
        par["nsl"] * par["nx"] * par["nz"],
        par["nsl"] * par["ny"] * par["nz"],
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-4 if dtype == np.float32 else 1e-6,
        backend=backend,
    )
    assert_array_almost_equal(
        Fop @ x.ravel(), np.einsum("kxy,kyz->kxz", F, x).ravel(), decimal=4
    )
    assert_array_almost_equal(
        Fop.H @ y.ravel(), np.einsum("kxy,kxz->kyz", F.conj(), y).ravel(), decimal=4
    )
