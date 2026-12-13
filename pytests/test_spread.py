import numpy as np
import pytest

import pylops.basicoperators.spread as spread_module
from pylops.basicoperators import Spread
from pylops.utils import dottest
from pylops.utils.deps import numba_enabled

if numba_enabled:
    from numba import jit

par1 = {
    "nx0": 7,
    "nt0": 11,
    "nx": 9,
    "nt": 13,
    "interp": False,
    "dtype": "float32",
}  # nearest interpolation, fp32
par1d = {
    "nx0": 7,
    "nt0": 11,
    "nx": 9,
    "nt": 13,
    "interp": False,
    "dtype": "float64",
}  # nearest interpolation, fp64
par2 = {
    "nx0": 7,
    "nt0": 11,
    "nx": 9,
    "nt": 13,
    "interp": True,
    "dtype": "float32",
}  # linear interpolation, fp32
par2d = {
    "nx0": 7,
    "nt0": 11,
    "nx": 9,
    "nt": 13,
    "interp": True,
    "dtype": "float64",
}  # linear interpolation, fp64


def _tables(par):
    """Random look-up tables of time indices (with some curves leaving the
    data domain, i.e. NaN) and linear interpolation weights"""
    nt = par["nt"] - 1 if par["interp"] else par["nt"]
    table = np.random.randint(0, nt, (par["nx0"], par["nt0"], par["nx"])).astype(
        np.float64
    )
    table[np.random.uniform(0, 1, table.shape) < 0.2] = np.nan
    dtable = np.random.uniform(0, 1, table.shape) if par["interp"] else None
    return table, dtable


def _fh(table, dtable, engine):
    """Function handle reading from look-up tables (jit-compiled and always
    returning indices and weights when ``engine='numba'``)"""
    if engine == "numba" and numba_enabled:
        dtable = table if dtable is None else dtable

        @jit(nopython=True, nogil=True)
        def fh(ix0, it0):
            return table[ix0, it0], dtable[ix0, it0]

    elif dtable is None:

        def fh(ix0, it0):
            return table[ix0, it0]

    else:

        def fh(ix0, it0):
            return table[ix0, it0], dtable[ix0, it0]

    return fh


def test_Spread_unknown_engine():
    """Check error is raised if unknown engine is passed"""
    with pytest.raises(ValueError, match="engine must be 'numpy' or 'numba'"):
        _ = Spread((3, 4), (5, 4), table=np.zeros((3, 4, 5)), engine="foo")


def test_Spread_no_table_fh():
    """Check error is raised if neither table nor fh are passed"""
    with pytest.raises(NotImplementedError, match="Provide either table or fh"):
        _ = Spread((3, 4), (5, 4))


def test_Spread_table_and_fh():
    """Check error is raised if both table and fh are passed"""
    table = np.zeros((3, 4, 5))
    with pytest.raises(ValueError, match="Provide only one of table or fh"):
        _ = Spread((3, 4), (5, 4), table=table, fh=_fh(table, None, "numpy"))


def test_Spread_wrong_table_shape():
    """Check error is raised if table has wrong shape"""
    with pytest.raises(ValueError, match="table must have shape"):
        _ = Spread((3, 4), (5, 4), table=np.zeros((3, 4, 6)))


def test_Spread_table_out_of_bounds():
    """Check error is raised if table contains indices larger than nt"""
    with pytest.raises(ValueError, match="Values in table must be smaller than nt"):
        _ = Spread((3, 4), (5, 4), table=np.full((3, 4, 5), 5.0))


def test_Spread_wrong_dtable_shape():
    """Check error is raised if dtable has wrong shape"""
    with pytest.raises(ValueError, match="dtable must have shape"):
        _ = Spread(
            (3, 4), (5, 4), table=np.zeros((3, 4, 5)), dtable=np.zeros((3, 4, 6))
        )


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_Spread_numba_missing(par, monkeypatch):
    """Check engine falls back to numpy if numba is requested but missing"""
    monkeypatch.setattr(spread_module, "jit_message", "numba missing")
    monkeypatch.delattr(spread_module, "jit", raising=False)
    table, dtable = _tables(par)
    Sop = Spread(
        (par["nx0"], par["nt0"]),
        (par["nx"], par["nt"]),
        table=table,
        dtable=dtable,
        engine="numba",
        dtype=par["dtype"],
    )
    assert Sop.engine == "numpy"


@pytest.mark.parametrize("par", [(par1), (par1d), (par2), (par2d)])
@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_Spread_table(par, engine):
    """Dot-test and forward/adjoint with correct dtypes"""
    table, dtable = _tables(par)
    Sop = Spread(
        (par["nx0"], par["nt0"]),
        (par["nx"], par["nt"]),
        table=table,
        dtable=dtable,
        engine=engine,
        dtype=par["dtype"],
    )
    assert Sop.engine == (engine if numba_enabled else "numpy")
    assert Sop.interp == par["interp"]
    assert dottest(
        Sop,
        par["nx"] * par["nt"],
        par["nx0"] * par["nt0"],
        rtol=1e-4 if par["dtype"] == "float32" else 1e-6,
    )

    x = np.random.normal(0, 1, (par["nx0"], par["nt0"])).astype(par["dtype"])
    y = Sop @ x
    xadj = Sop.H @ y
    assert y.dtype == par["dtype"]
    assert xadj.dtype == par["dtype"]


@pytest.mark.parametrize("par", [(par1), (par1d), (par2), (par2d)])
@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_Spread_onthefly(par, engine):
    """Dot-test and forward/adjoint with correct dtypes"""
    table, dtable = _tables(par)
    Sop = Spread(
        (par["nx0"], par["nt0"]),
        (par["nx"], par["nt"]),
        fh=_fh(table, dtable, engine),
        interp=par["interp"],
        engine=engine,
        dtype=par["dtype"],
    )
    assert Sop.engine == (engine if numba_enabled else "numpy")
    assert Sop.interp == par["interp"]
    assert dottest(
        Sop,
        par["nx"] * par["nt"],
        par["nx0"] * par["nt0"],
        rtol=1e-4 if par["dtype"] == "float32" else 1e-6,
    )

    x = np.random.normal(0, 1, (par["nx0"], par["nt0"])).astype(par["dtype"])
    y = Sop @ x
    xadj = Sop.H @ y
    assert y.dtype == par["dtype"]
    assert xadj.dtype == par["dtype"]
