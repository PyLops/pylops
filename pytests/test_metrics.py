import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np

    backend = "cupy"
else:
    import numpy as np

    backend = "numpy"

import pytest

from pylops.utils.metrics import mae, mse, psnr, snr

par1 = {"nx": 11, "dtype": "float64"}  # float64
par2 = {"nx": 11, "dtype": "float32"}  # float32
par3 = {"dtype": "uint8"}
par4 = {"dtype": "int8"}
par5 = {"dtype": "uint16"}
par6 = {"dtype": "int16"}
par7 = {"dtype": "uint32"}
par8 = {"dtype": "int32"}
par9 = {"dtype": "uint64"}
par10 = {"dtype": "int64"}


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_mae(par):
    """Check MAE with same vector and vector of zeros"""
    xref = np.ones(par["nx"])
    xcmp = np.zeros(par["nx"])

    maesame = mae(xref, xref)
    maecmp = mae(xref, xcmp)
    assert maesame == 0.0
    assert maecmp == 1.0


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_mse(par):
    """Check MSE with same vector and vector of zeros"""
    xref = np.ones(par["nx"])
    xcmp = np.zeros(par["nx"])

    msesame = mse(xref, xref)
    msecmp = mse(xref, xcmp)
    assert msesame == 0.0
    assert msecmp == 1.0


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_snr(par):
    """Check SNR with same vector and vector of zeros"""
    xref = np.random.normal(0, 1, par["nx"])
    xcmp = np.zeros(par["nx"])

    snrsame = snr(xref, xref)
    snrcmp = snr(xref, xcmp)
    assert snrsame == np.inf
    assert snrcmp == 0.0


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_psnr(par):
    """Check PSNR with same vector and vector of zeros"""
    xref = np.ones(par["nx"])
    xcmp = np.zeros(par["nx"])

    psnrsame = psnr(xref, xref, xmax=1.0, xmin=0.0)
    psnrcmp = psnr(xref, xcmp, xmax=1.0, xmin=0.0)
    assert psnrsame == np.inf
    assert psnrcmp == 0.0


@pytest.mark.parametrize("par", [par3, par4, par5, par6, par7, par8])
@pytest.mark.parametrize("metric", [mae, mse, snr, psnr])
def test_integer_metrics(par, metric):
    """Check full-scale integer samples against the same signal in floating point"""
    limits = np.iinfo(par["dtype"])
    xref = np.array([limits.min, limits.max], dtype=par["dtype"])
    xcmp = np.array([limits.max, limits.max - 1], dtype=par["dtype"])
    kwargs = {"xmin": None} if metric is psnr else {}

    expected = metric(xref.astype(float), xcmp.astype(float), **kwargs)
    np.testing.assert_allclose(metric(xref, xcmp, **kwargs), expected)


@pytest.mark.parametrize("par", [par9, par10])
def test_adjacent_large_integers(par):
    """Keep differences between samples that round to the same float64 value"""
    limit = np.iinfo(par["dtype"]).max
    xref = np.array([limit], dtype=par["dtype"])
    xcmp = np.array([limit - 1], dtype=par["dtype"])

    assert mae(xref, xcmp) == 1
    assert mse(xref, xcmp) == 1
