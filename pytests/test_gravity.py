import os

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

from pylops.optimization.basic import lsqr
from pylops.utils import dottest
from pylops.waveeqprocessing.gravity import GAMMA, Gravity

pytestmark = pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)

PAR = {
    "ny": 4,
    "nx": 6,
    "nz": 5,
    "dy": 30.0,
    "dx": 20.0,
    "dz": 10.0,
    "nry": 5,
    "nrx": 7,
    "imag": 0,
    "dtype": "float64",
}

par1 = {**PAR, "kind": "prism", "engine": "numpy"}
par2 = {**PAR, "kind": "prism", "engine": "numba"}
par3 = {**PAR, "kind": "point", "engine": "numpy"}
par4 = {**PAR, "kind": "point", "engine": "numba"}
par1s = {**par1, "dtype": "float32"}
par2s = {**par2, "dtype": "float32"}
par3s = {**par3, "dtype": "float32"}
par4s = {**par4, "dtype": "float32"}
par1j = {**par1, "imag": 1j, "dtype": "complex128"}
par2j = {**par2, "imag": 1j, "dtype": "complex128"}
par3j = {**par3, "imag": 1j, "dtype": "complex128"}
par4j = {**par4, "imag": 1j, "dtype": "complex128"}

pars = [par1, par2, par3, par4]
pars_all = pars + [par1s, par2s, par3s, par4s, par1j, par2j, par3j, par4j]


def _axes(par):
    """Axes of voxel centres, with top of the model at z=0"""
    y = np.arange(par["ny"]) * par["dy"]
    x = np.arange(par["nx"]) * par["dx"]
    z = (np.arange(par["nz"]) + 0.5) * par["dz"]
    return z, x, y


def _recs(par, zrec):
    """Regular grid of receivers at constant depth, extending beyond the model"""
    ry = np.linspace(-par["dy"], par["ny"] * par["dy"], par["nry"])
    rx = np.linspace(-par["dx"], par["nx"] * par["dx"], par["nrx"])
    ryy, rxx = np.meshgrid(ry, rx, indexing="ij")
    return np.vstack((ryy.ravel(), rxx.ravel(), np.full(ryy.size, zrec)))


def _random(par, n):
    """Random vector of size n"""
    x = np.random.normal(0, 1, n) + par["imag"] * np.random.normal(0, 1, n)
    return x.astype(par["dtype"])


def _dense(par, z, x, y, recs):
    """Dense matrix from explicit summation over the corners of each voxel"""
    Y, X, Z = np.meshgrid(y, x, z, indexing="ij")
    G = np.zeros((recs.shape[1], Y.size))
    for ir, (yr, xr, zr) in enumerate(recs.T):
        if par["kind"] == "point":
            r = np.sqrt((Y - yr) ** 2 + (X - xr) ** 2 + (Z - zr) ** 2)
            K = par["dy"] * par["dx"] * par["dz"] * (Z - zr) / r**3
        else:
            K = np.zeros_like(Y)
            for sy in (-1, 1):
                for sx in (-1, 1):
                    for sz in (-1, 1):
                        yc = Y + sy * par["dy"] / 2 - yr
                        xc = X + sx * par["dx"] / 2 - xr
                        zc = Z + sz * par["dz"] / 2 - zr
                        r = np.sqrt(yc**2 + xc**2 + zc**2)
                        K += (sy * sx * sz) * (
                            zc * np.arctan(xc * yc / (zc * r))
                            - xc * np.log(yc + r)
                            - yc * np.log(xc + r)
                        )
        G[ir] = GAMMA * K.ravel()
    return G


@pytest.mark.parametrize("par", [(par1)])
def test_Gravity_kind(par):
    """Check error is raised for unknown kind"""
    with pytest.raises(ValueError, match="kind must be"):
        Gravity(*_axes(par), _recs(par, -5.0), kind="sphere")


@pytest.mark.parametrize("par", [(par1)])
def test_Gravity_engine(par):
    """Check error is raised for unsupported engine"""
    with pytest.raises(ValueError, match="engine must be"):
        Gravity(*_axes(par), _recs(par, -5.0), engine="cuda")


@pytest.mark.parametrize("par", [(par1)])
def test_Gravity_recs(par):
    """Check error is raised for receivers with wrong shape"""
    with pytest.raises(ValueError, match="recs must have shape"):
        Gravity(*_axes(par), _recs(par, -5.0)[:2])


@pytest.mark.parametrize("par", [(par1)])
def test_Gravity_axes(par):
    """Check error is raised for short, decreasing and irregular axes"""
    z, x, y = _axes(par)
    recs = _recs(par, -5.0)
    with pytest.raises(ValueError, match="y must be .* at least two samples"):
        Gravity(z, x, y[:1], recs)
    with pytest.raises(ValueError, match="z must be increasing"):
        Gravity(z[::-1], x, y, recs)
    with pytest.raises(ValueError, match="x must be .* regularly sampled"):
        Gravity(z, x**2, y, recs)


@pytest.mark.parametrize("par", [(par3)])
def test_Gravity_point_singular(par):
    """Check error is raised for receiver at the centre of a voxel with point kernel"""
    z, x, y = _axes(par)
    recs = np.array([[y[1]], [x[2]], [z[3]]])
    with pytest.raises(ValueError, match="cannot coincide"):
        Gravity(z, x, y, recs, kind=par["kind"])


@pytest.mark.parametrize("par", pars_all)
def test_Gravity(par):
    """Dot-test and comparison of forward and adjoint with dense matrix"""
    z, x, y = _axes(par)
    recs = _recs(par, -7.0)
    nr = par["nry"] * par["nrx"]
    nm = par["ny"] * par["nx"] * par["nz"]
    rtol = 1e-4 if par["dtype"] == "float32" else 1e-8

    Gop = Gravity(
        z, x, y, recs, kind=par["kind"], engine=par["engine"], dtype=par["dtype"]
    )
    assert dottest(
        Gop,
        nr,
        nm,
        rtol=1e-3 if par["dtype"] == "float32" else 1e-6,
        complexflag=0 if par["imag"] == 0 else 3,
    )

    G = _dense(par, z, x, y, recs)
    m = _random(par, nm)
    d = _random(par, nr)
    dobs = Gop @ m
    madj = (Gop.H @ d).ravel()
    assert dobs.dtype == np.dtype(par["dtype"])
    assert madj.dtype == np.dtype(par["dtype"])
    assert_allclose(dobs, G @ m, rtol=0, atol=rtol * np.abs(G @ m).max())
    assert_allclose(madj, G.T @ d, rtol=0, atol=rtol * np.abs(G.T @ d).max())


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_Gravity_receivers_on_voxels(par):
    """Receivers at corners, edges, faces and centres of voxels: values must be equal
    to those of receivers at a negligible distance"""
    z, x, y = _axes(par)
    dy, dx, dz = par["dy"] / 2, par["dx"] / 2, par["dz"] / 2
    shifts = np.array(
        [
            [sy * dy, sx * dx, sz * dz]
            for sy in (-1, 0, 1)
            for sx in (-1, 0, 1)
            for sz in (-1, 0, 1)
        ]
    ).T
    recs = np.array([[y[1]], [x[2]], [z[2]]]) + shifts
    nm = par["ny"] * par["nx"] * par["nz"]

    Gop = Gravity(z, x, y, recs, kind=par["kind"], engine=par["engine"])
    assert dottest(Gop, 27, nm)

    Gop1 = Gravity(z, x, y, recs + 1e-6, kind=par["kind"], engine=par["engine"])
    m = _random(par, nm)
    d = _random(par, 27)
    assert_array_almost_equal(Gop @ m, Gop1 @ m, decimal=5)
    assert_array_almost_equal(Gop.H @ d, Gop1.H @ d, decimal=5)


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_Gravity_slab(par):
    """Response of a very wide slab must match that of an infinite one"""
    z, x, y = _axes(par)
    x, y = 1e5 * (x - x.mean()), 1e5 * (y - y.mean())
    recs = np.array([[0.0], [0.0], [-10.0]])
    rho = 0.3

    Gop = Gravity(z, x, y, recs, kind=par["kind"], engine=par["engine"])
    d = Gop @ np.full(par["ny"] * par["nx"] * par["nz"], rho)
    assert_allclose(d, 2 * np.pi * GAMMA * rho * par["nz"] * par["dz"], rtol=1e-3)


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_Gravity_prism_vs_point(par):
    """Prism and point kernels must agree for distant receivers"""
    z, x, y = _axes(par)
    recs = _recs(par, -3000.0)
    m = np.abs(_random(par, par["ny"] * par["nx"] * par["nz"]))

    d = Gravity(z, x, y, recs, kind="prism", engine=par["engine"]) @ m
    dpoint = Gravity(z, x, y, recs, kind="point", engine=par["engine"]) @ m
    assert_allclose(d, dpoint, rtol=1e-4)


@pytest.mark.parametrize("par", pars)
def test_Gravity_inversion(par):
    """Inversion of a thin model with receivers close to the voxels"""
    par = {**par, "nz": 2}
    z, x, y = _axes(par)
    # receivers above and below each column of voxels
    ryy, rxx = np.meshgrid(y, x, indexing="ij")
    recs = np.hstack(
        [
            np.vstack((ryy.ravel(), rxx.ravel(), np.full(ryy.size, zrec)))
            for zrec in (-1.0, -6.0, 2 * par["dz"] + 1.0)
        ]
    )
    nm = par["ny"] * par["nx"] * par["nz"]

    Gop = Gravity(z, x, y, recs, kind=par["kind"], engine=par["engine"])
    m = _random(par, nm)
    minv = lsqr(
        Gop, Gop @ m, x0=np.zeros(nm), niter=1000, atol=1e-14, btol=1e-14, conlim=1e14
    )[0]
    assert_array_almost_equal(m, minv, decimal=4)
