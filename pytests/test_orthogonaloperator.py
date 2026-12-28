import os
import sys
from importlib.util import find_spec

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np
    from cupy.testing import assert_array_almost_equal

    backend = "cupy"
else:
    import numpy as np
    from numpy.testing import assert_array_almost_equal

    backend = "numpy"
import pytest

from pylops import LinearOperator
from pylops.basicoperators import (
    BlockDiag,
    Flip,
    Identity,
    Kronecker,
    MatrixMult,
    Pad,
    Restriction,
    Roll,
    Transpose,
)
from pylops.orthogonaloperator import OrthogonalOperator
from pylops.signalprocessing import (
    DCT,
    DWT,
    DWT2D,
    DWTND,
    FFT,
    FFT2D,
    FFTND,
    SWT,
    SWT2D,
    SWTND,
)
from pylops.utils import dottest, mkl_fft_enabled

par1 = {"n": 21, "m": 11, "p": 5, "imag": 0, "dtype": "float32"}  # real (fp32)
par1d = {"n": 21, "m": 11, "p": 5, "imag": 0, "dtype": "float64"}  # real (fp64)
par1j = {
    "n": 21,
    "m": 11,
    "p": 5,
    "imag": 1j,
    "dtype": "complex128",
}  # complex (cp128)

# sizes for PyLops operators: ``n`` is a power of 2, ``n1`` is not, and
# ``nsmall`` and ``nlarge`` are smaller and larger than ``n``
parops = {"n": 16, "n1": 20, "ny": 8, "nsmall": 8, "nlarge": 32}

# skip FFT engines that are not available (on Linux, pyFFTW may resolve FFTW
# planner symbols to oneMKL)
skip_fftw = pytest.mark.skipif(
    backend == "cupy" or (sys.platform == "linux" and find_spec("mkl") is not None),
    reason="fftw does not work with CuPy and can conflict with oneMKL on Linux",
)
skip_mkl_fft = pytest.mark.skipif(
    backend == "cupy" or not mkl_fft_enabled,
    reason="mkl_fft does not work with CuPy or is not installed",
)

# operators derived from orthogonal operators A and B that are orthogonal
orthogonal_derived = {
    "identity": lambda A, B: A,
    "adjoint": lambda A, B: A.H,
    "transpose": lambda A, B: A.T,
    "conj": lambda A, B: A.conj(),
    "conjadjoint": lambda A, B: A.conj().H,
    "neg": lambda A, B: -A,
    "negadjoint": lambda A, B: (-A).H,
    "lscaled": lambda A, B: -1 * A,
    "rscaled": lambda A, B: A * -1,
    "rdiv": lambda A, B: A / -1,
    "power": lambda A, B: A**3,
    "poweradjoint": lambda A, B: (A**3).H,
    "product": lambda A, B: A * B,
    "matmul": lambda A, B: A @ B,
    "productadjoint": lambda A, B: (A * B).H,
    "nested": lambda A, B: (-(A.H * B.T)) ** 2,
}

# operators derived from orthogonal operators A and B that are not orthogonal
nonorthogonal_derived = {
    "lscaled": lambda A, B, M: 2 * A,
    "rscaled": lambda A, B, M: A * 2,
    "sum": lambda A, B, M: A + B,
    "sub": lambda A, B, M: A - B,
    "product": lambda A, B, M: A * M,
    "rproduct": lambda A, B, M: M * A,
}

# operators derived from orthogonal operators of different kinds, with
# A an isometry of size n x m, A1 an isometry of size m x p, C a
# coisometry of size m x n, F a full operator of size n x n, and their
# expected ortkind
semiorthogonal_derived = {
    "isometry_adjoint": (lambda A, A1, C, F: A.H, "coisometry"),
    "isometry_transpose": (lambda A, A1, C, F: A.T, "coisometry"),
    "coisometry_adjoint": (lambda A, A1, C, F: C.H, "isometry"),
    "isometry_conj": (lambda A, A1, C, F: A.conj(), "isometry"),
    "isometry_conjadjoint": (lambda A, A1, C, F: A.conj().H, "coisometry"),
    "isometry_neg": (lambda A, A1, C, F: -A, "isometry"),
    "isometry_negadjoint": (lambda A, A1, C, F: (-A).H, "coisometry"),
    "full_isometry": (lambda A, A1, C, F: F * A, "isometry"),
    "coisometry_full": (lambda A, A1, C, F: C * F, "coisometry"),
    "isometry_isometry": (lambda A, A1, C, F: A * A1, "isometry"),
    "coisometry_coisometry": (lambda A, A1, C, F: A1.H * C, "coisometry"),
    "isometry_isometry_adjoint": (lambda A, A1, C, F: (A * A1).H, "coisometry"),
    "isometry_coisometry": (lambda A, A1, C, F: A * C, None),
    "coisometry_isometry": (lambda A, A1, C, F: C * A, None),
}

# PyLops operators and their expected ortkind
pylops_orthogonal = {
    "FFT_full": (lambda p: FFT(dims=p["n"]), "full"),
    "FFT_pad": (lambda p: FFT(dims=p["n"], nfft=p["nlarge"]), "isometry"),
    "FFT_truncate": (lambda p: FFT(dims=p["n"], nfft=p["nsmall"]), "coisometry"),
    "FFT_realdtype": (lambda p: FFT(dims=p["n"], dtype="float64"), "isometry"),
    "FFT_real": (lambda p: FFT(dims=p["n"], real=True), "isometry"),
    "FFT_real_truncate": (
        lambda p: FFT(dims=p["n"], nfft=p["nsmall"], real=True),
        None,
    ),
    "FFT_shift": (
        lambda p: FFT(dims=p["n"], ifftshift_before=True, fftshift_after=True),
        "full",
    ),
    "FFT_scipy": (lambda p: FFT(dims=p["n"], engine="scipy"), "full"),
    "FFT_fftw_full": pytest.param(
        (lambda p: FFT(dims=p["n"], engine="fftw"), "full"),
        marks=skip_fftw,
    ),
    "FFT_fftw_pad": pytest.param(
        (lambda p: FFT(dims=p["n"], nfft=p["nlarge"], engine="fftw"), "isometry"),
        marks=skip_fftw,
    ),
    "FFT_fftw_truncate": pytest.param(
        (lambda p: FFT(dims=p["n"], nfft=p["nsmall"], engine="fftw"), "coisometry"),
        marks=skip_fftw,
    ),
    "FFT_fftw_real": pytest.param(
        (lambda p: FFT(dims=p["n"], real=True, engine="fftw"), "isometry"),
        marks=skip_fftw,
    ),
    "FFT_mkl_full": pytest.param(
        (lambda p: FFT(dims=p["n"], engine="mkl_fft"), "full"),
        marks=skip_mkl_fft,
    ),
    "FFT_mkl_pad": pytest.param(
        (lambda p: FFT(dims=p["n"], nfft=p["nlarge"], engine="mkl_fft"), "isometry"),
        marks=skip_mkl_fft,
    ),
    "FFT_mkl_truncate": pytest.param(
        (lambda p: FFT(dims=p["n"], nfft=p["nsmall"], engine="mkl_fft"), "coisometry"),
        marks=skip_mkl_fft,
    ),
    "FFT_mkl_real": pytest.param(
        (lambda p: FFT(dims=p["n"], real=True, engine="mkl_fft"), "isometry"),
        marks=skip_mkl_fft,
    ),
    "FFT2D_mkl_full": pytest.param(
        (lambda p: FFT2D(dims=(p["ny"], p["n"]), engine="mkl_fft"), "full"),
        marks=skip_mkl_fft,
    ),
    "FFTND_mkl_full": pytest.param(
        (lambda p: FFTND(dims=(p["ny"], p["ny"], p["n"]), engine="mkl_fft"), "full"),
        marks=skip_mkl_fft,
    ),
    "FFT_nonorm": (lambda p: FFT(dims=p["n"], norm="none"), None),
    "FFT_1/n": (lambda p: FFT(dims=p["n"], norm="1/n"), None),
    "FFT2D_full": (lambda p: FFT2D(dims=(p["ny"], p["n"])), "full"),
    "FFT2D_pad": (
        lambda p: FFT2D(dims=(p["ny"], p["n"]), nffts=(p["ny"], p["nlarge"])),
        "isometry",
    ),
    "FFT2D_truncate": (
        lambda p: FFT2D(dims=(p["ny"], p["n"]), nffts=(p["ny"], p["nsmall"])),
        "coisometry",
    ),
    "FFT2D_padtruncate": (
        lambda p: FFT2D(dims=(p["ny"], p["n"]), nffts=(p["n"], p["nsmall"])),
        None,
    ),
    "FFT2D_real": (lambda p: FFT2D(dims=(p["ny"], p["n"]), real=True), "isometry"),
    "FFTND_full": (lambda p: FFTND(dims=(p["ny"], p["ny"], p["n"])), "full"),
    "FFTND_real": (
        lambda p: FFTND(dims=(p["ny"], p["ny"], p["n"]), real=True),
        "isometry",
    ),
    "DCT_type1": (lambda p: DCT(dims=p["n"], type=1), "full"),
    "DCT_type2": (lambda p: DCT(dims=(p["ny"], p["n"]), type=2), "full"),
    "DWT_haar": (lambda p: DWT(dims=p["n"], wavelet="haar", level=3), "full"),
    "DWT_db4": (lambda p: DWT(dims=p["n"], wavelet="db4", level=2), "full"),
    "DWT_pad": (lambda p: DWT(dims=p["n1"], wavelet="sym4", level=2), "isometry"),
    "DWT_bior": (lambda p: DWT(dims=p["n"], wavelet="bior2.2"), None),
    "DWT_dmey": (lambda p: DWT(dims=p["n"], wavelet="dmey"), None),
    "DWT2D_full": (lambda p: DWT2D(dims=(p["ny"], p["n"]), wavelet="db2"), "full"),
    "DWT2D_pad": (
        lambda p: DWT2D(dims=(p["ny"], p["n1"]), wavelet="db2"),
        "isometry",
    ),
    "DWTND_full": (
        lambda p: DWTND(dims=(p["ny"], p["ny"], p["n"]), wavelet="coif1"),
        "full",
    ),
    "DWTND_bior": (
        lambda p: DWTND(dims=(p["ny"], p["ny"], p["n"]), wavelet="bior2.2"),
        None,
    ),
    "SWT_haar": (lambda p: SWT(dims=p["n1"], wavelet="haar", level=2), "isometry"),
    "SWT_bior": (lambda p: SWT(dims=p["n"], wavelet="bior2.2"), None),
    "SWT2D_db2": (lambda p: SWT2D(dims=(p["ny"], p["n"]), wavelet="db2"), "isometry"),
    "SWTND_db2": (
        lambda p: SWTND(dims=(p["ny"], p["ny"], p["n"]), wavelet="db2"),
        "isometry",
    ),
    "Identity_full": (lambda p: Identity(p["n"]), "full"),
    "Identity_pad": (lambda p: Identity(p["n"], p["nsmall"]), "isometry"),
    "Identity_truncate": (lambda p: Identity(p["nsmall"], p["n"]), "coisometry"),
    "Pad": (lambda p: Pad(p["n"], (1, 2)), "isometry"),
    "Pad_none": (lambda p: Pad(p["n"], (0, 0)), "full"),
    "Restriction": (lambda p: Restriction(p["n"], [0, 2, 5]), "coisometry"),
    "Restriction_permutation": (
        lambda p: Restriction(p["ny"], [3, 1, 0, 2, 7, 6, 5, 4]),
        "full",
    ),
    "Restriction_repeated": (lambda p: Restriction(p["n"], [0, 2, 2]), None),
    "Roll": (lambda p: Roll(p["n"], shift=3), "full"),
    "Flip": (lambda p: Flip((p["ny"], p["n"]), axis=0), "full"),
    "Transpose": (lambda p: Transpose((p["ny"], p["n"]), axes=(1, 0)), "full"),
}


class _QOperator(OrthogonalOperator):
    """Orthogonal operator from the Q factor of a QR decomposition"""

    def __init__(self, Q, dtype, ortkind="full"):
        self.Q = Q
        super().__init__(dtype=np.dtype(dtype), shape=Q.shape)
        self.ortkind = ortkind

    def _matvec(self, x):
        return self.Q @ x

    def _rmatvec(self, x):
        return self.Q.conj().T @ x


def _random(par, n, m):
    """Create random matrix"""
    A = np.random.normal(0.0, 1.0, (n, m)) + par["imag"] * np.random.normal(
        0.0, 1.0, (n, m)
    )
    return A.astype(par["dtype"])


def _orthogonal(par, n=None, m=None, ortkind="full"):
    """Create random (semi-)orthogonal operator of size n x m"""
    n = par["n"] if n is None else n
    m = n if m is None else m
    if ortkind == "coisometry":
        Q = np.linalg.qr(_random(par, m, n))[0].conj().T
    else:
        Q = np.linalg.qr(_random(par, n, m))[0]
    return _QOperator(Q, dtype=par["dtype"], ortkind=ortkind)


def _check_orthogonality(Op, ortkind, xcomplex, ycomplex, rtol):
    """Check that the operator has the expected ortkind"""
    x = np.random.normal(0.0, 1.0, Op.shape[1])
    y = np.random.normal(0.0, 1.0, Op.shape[0])
    if xcomplex:
        x = x + 1j * np.random.normal(0.0, 1.0, Op.shape[1])
    if ycomplex:
        y = y + 1j * np.random.normal(0.0, 1.0, Op.shape[0])
    isometry = np.linalg.norm(Op.rmatvec(Op.matvec(x)) - x) <= rtol * np.linalg.norm(x)
    coisometry = np.linalg.norm(Op.matvec(Op.rmatvec(y)) - y) <= rtol * np.linalg.norm(
        y
    )
    expected = {
        (True, True): "full",
        (True, False): "isometry",
        (False, True): "coisometry",
        (False, False): None,
    }[(bool(isometry), bool(coisometry))]
    assert ortkind == expected


@pytest.mark.parametrize("par", [(par1), (par1d), (par1j)])
@pytest.mark.parametrize("ortkind", ["full", "isometry", "coisometry"])
def test_OrthogonalOperator_semiorthogonal(par, ortkind):
    """Dot-test, lipschitz, cond and inversion for orthogonal and
    semi-orthogonal operators"""
    nr, nc = {
        "full": (par["n"], par["n"]),
        "isometry": (par["n"], par["m"]),
        "coisometry": (par["m"], par["n"]),
    }[ortkind]
    Op = _orthogonal(par, nr, nc, ortkind=ortkind)
    decimal = 4 if par["dtype"] == "float32" else 8

    assert Op.lipschitz() == 1.0
    assert Op.lipschitz(square=True) == 1.0
    assert Op.cond() == (np.inf if ortkind == "coisometry" else 1.0)
    assert dottest(
        Op,
        nr,
        nc,
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-4 if par["dtype"] == "float32" else 1e-6,
        backend=backend,
    )

    # inversion: exact for full and isometry, minimum-norm for coisometry
    x = np.random.normal(0.0, 1.0, nc) + par["imag"] * np.random.normal(0.0, 1.0, nc)
    y = Op @ x
    xinv = Op / y
    assert_array_almost_equal(Op.div(y), xinv, decimal=decimal)
    if ortkind == "coisometry":
        assert_array_almost_equal(Op @ xinv, y, decimal=decimal)
        assert_array_almost_equal(xinv, Op.H @ y, decimal=decimal)
    else:
        assert_array_almost_equal(xinv, x, decimal=decimal)


@pytest.mark.parametrize("par", [(par1d), (par1j)])
def test_OrthogonalOperator_none(par):
    """Operators with ortkind=None behave as generic LinearOperator"""
    Op = _QOperator(_random(par, par["n"], par["m"]), dtype=par["dtype"])
    Op.ortkind = None
    Op1 = LinearOperator(Op=Op)

    assert Op.lipschitz(backend=backend) == pytest.approx(
        Op1.lipschitz(backend=backend)
    )
    if backend == "numpy":
        assert Op.cond(backend=backend) == pytest.approx(Op1.cond(backend=backend))

    x = np.random.normal(0.0, 1.0, par["m"]) + par["imag"] * np.random.normal(
        0.0, 1.0, par["m"]
    )
    y = Op @ x
    assert_array_almost_equal(Op / y, Op1 / y, decimal=8)
    for Dop in [Op.H, Op.T, Op.conj(), -Op, Op.H * Op]:
        assert not isinstance(Dop, OrthogonalOperator)


@pytest.mark.parametrize("par", [(par1), (par1d), (par1j)])
@pytest.mark.parametrize(
    "derived", orthogonal_derived.values(), ids=orthogonal_derived.keys()
)
def test_OrthogonalOperator_derived(par, derived):
    """Dot-test, lipschitz and inversion for operators derived from
    orthogonal operators that are themselves orthogonal"""
    Aop, Bop = _orthogonal(par), _orthogonal(par)
    Dop = derived(Aop, Bop)

    assert isinstance(Dop, OrthogonalOperator)
    assert Dop.ortkind == "full"
    assert Dop.lipschitz() == 1.0
    assert Dop.lipschitz(square=True) == 1.0
    assert dottest(
        Dop,
        par["n"],
        par["n"],
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-4 if par["dtype"] == "float32" else 1e-6,
        backend=backend,
    )

    x = np.random.normal(0.0, 1.0, par["n"]) + par["imag"] * np.random.normal(
        0.0, 1.0, par["n"]
    )
    y = Dop @ x
    assert_array_almost_equal(Dop / y, x, decimal=4 if par["dtype"] == "float32" else 8)
    assert_array_almost_equal(
        Dop.div(y), x, decimal=4 if par["dtype"] == "float32" else 8
    )


@pytest.mark.parametrize("par", [(par1), (par1d), (par1j)])
@pytest.mark.parametrize(
    "derived", nonorthogonal_derived.values(), ids=nonorthogonal_derived.keys()
)
def test_OrthogonalOperator_nonorthogonal_derived(par, derived):
    """Operators derived from orthogonal operators that are not orthogonal
    are not instances of OrthogonalOperator"""
    Aop, Bop = _orthogonal(par), _orthogonal(par)
    Mop = MatrixMult(_random(par, par["n"], par["n"]), dtype=par["dtype"])
    Dop = derived(Aop, Bop, Mop)

    assert not isinstance(Dop, OrthogonalOperator)
    assert dottest(
        Dop,
        par["n"],
        par["n"],
        complexflag=0 if par["imag"] == 0 else 3,
        rtol=1e-4 if par["dtype"] == "float32" else 1e-6,
        backend=backend,
    )


@pytest.mark.parametrize("par", [(par1d), (par1j)])
@pytest.mark.parametrize(
    "derived", semiorthogonal_derived.values(), ids=semiorthogonal_derived.keys()
)
def test_OrthogonalOperator_semiorthogonal_derived(par, derived):
    """Orthogonality of operators derived from orthogonal operators of
    different kinds"""
    derived, ortkind = derived
    Aop = _orthogonal(par, par["n"], par["m"], ortkind="isometry")
    A1op = _orthogonal(par, par["m"], par["p"], ortkind="isometry")
    Cop = _orthogonal(par, par["m"], par["n"], ortkind="coisometry")
    Fop = _orthogonal(par, par["n"], par["n"], ortkind="full")
    Dop = derived(Aop, A1op, Cop, Fop)

    assert isinstance(Dop, OrthogonalOperator) == (ortkind is not None)
    if ortkind is not None:
        assert Dop.ortkind == ortkind
    _check_orthogonality(Dop, ortkind, par["imag"] != 0, par["imag"] != 0, rtol=1e-8)
    assert dottest(
        Dop,
        Dop.shape[0],
        Dop.shape[1],
        complexflag=0 if par["imag"] == 0 else 3,
        backend=backend,
    )


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("par", [(parops)])
@pytest.mark.parametrize(
    "operator", pylops_orthogonal.values(), ids=pylops_orthogonal.keys()
)
def test_OrthogonalOperator_pylops(par, operator):
    """Orthogonality of PyLops operators matches their actual behaviour"""
    operator, ortkind = operator
    Op = operator(par)
    ycomplex = bool(np.iscomplexobj(np.ones(1, dtype=Op.dtype)))
    xcomplex = ycomplex and Op.clinear

    assert isinstance(Op, OrthogonalOperator)
    assert Op.ortkind == ortkind
    _check_orthogonality(Op, ortkind, xcomplex, ycomplex, rtol=1e-8)
    if ortkind is not None:
        assert Op.lipschitz() == 1.0
    assert dottest(
        Op,
        Op.shape[0],
        Op.shape[1],
        complexflag=int(xcomplex) + 2 * int(ycomplex),
        backend=backend,
    )


@pytest.mark.parametrize("par", [(par1d), (par1j)])
@pytest.mark.parametrize("composition", ["Kronecker", "BlockDiag"])
@pytest.mark.parametrize(
    "ortkind1, ortkind2, expected",
    [
        ("full", "full", "full"),
        ("full", "isometry", "isometry"),
        ("isometry", "isometry", "isometry"),
        ("coisometry", "full", "coisometry"),
        ("coisometry", "coisometry", "coisometry"),
        ("isometry", "coisometry", None),
        (None, "full", None),
    ],
)
def test_OrthogonalOperator_composed(par, composition, ortkind1, ortkind2, expected):
    """Orthogonality of Kronecker and BlockDiag of orthogonal operators"""
    shapes = {
        "full": (par["p"], par["p"]),
        "isometry": (par["m"], par["p"]),
        "coisometry": (par["p"], par["m"]),
        None: (par["p"], par["p"]),
    }
    Op1, Op2 = (
        MatrixMult(
            np.random.normal(0, 1, shapes[kind])
            + par["imag"] * np.random.normal(0, 1, shapes[kind]),
            dtype=par["dtype"],
        )
        if kind is None
        else _orthogonal(par, *shapes[kind], ortkind=kind)
        for kind in (ortkind1, ortkind2)
    )
    if composition == "Kronecker":
        Op = Kronecker(Op1, Op2, dtype=par["dtype"])
    else:
        Op = BlockDiag([Op1, Op2])
    nr, nc = Op.shape

    assert Op.ortkind == expected
    _check_orthogonality(Op, expected, par["imag"] != 0, par["imag"] != 0, rtol=1e-8)
    assert dottest(
        Op,
        nr,
        nc,
        complexflag=0 if par["imag"] == 0 else 3,
        backend=backend,
    )
    if expected is not None:
        assert Op.lipschitz() == 1.0
        # inversion (exact solution for full and isometry operators)
        x = np.random.normal(0, 1, nc) + par["imag"] * np.random.normal(0, 1, nc)
        xinv = Op / (Op @ x)
        assert_array_almost_equal(Op @ xinv, Op @ x, decimal=8)


@pytest.mark.parametrize("composition", ["Kronecker", "BlockDiag"])
def test_OrthogonalOperator_composed_realinput(composition):
    """Orthogonality of Kronecker and BlockDiag of operators acting on
    real inputs"""
    Op1 = FFT(dims=parops["n"], real=True)
    Op2 = FFT(dims=parops["n"])
    if composition == "Kronecker":
        assert Kronecker(Op1, Op2, dtype="complex128").ortkind is None
    else:
        Op = BlockDiag([Op1, FFT(dims=parops["n"], dtype="float64")])
        assert Op.ortkind == "isometry"
        _check_orthogonality(Op, "isometry", False, True, rtol=1e-8)
