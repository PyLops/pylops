import concurrent.futures as mt
import multiprocessing as mp
import os

if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
    import cupy as np
    from cupy.testing import assert_array_almost_equal, assert_array_equal

    backend = "cupy"
else:
    import numpy as np
    from numpy.testing import assert_array_almost_equal, assert_array_equal

    backend = "numpy"
import numpy as npp
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator as spLinearOperator

import pylops
from pylops import LinearOperator
from pylops.basicoperators import (
    BlockDiag,
    Diagonal,
    FirstDerivative,
    HStack,
    MatrixMult,
    Real,
    Symmetrize,
    VStack,
    Zero,
)
from pylops.signalprocessing import Shift
from pylops.utils import dottest
from pylops.utils._internal import _get_dtype

par1 = {"ny": 11, "nx": 11, "imag": 0, "dtype": "float64"}  # square real
par2 = {"ny": 21, "nx": 11, "imag": 0, "dtype": "float64"}  # overdetermined real
par1j = {"ny": 11, "nx": 11, "imag": 1j, "dtype": "complex128"}  # square imag
par2j = {"ny": 21, "nx": 11, "imag": 1j, "dtype": "complex128"}  # overdetermined imag
par1s = {"ny": 11, "nx": 11, "imag": 0, "dtype": "float32"}  # square real single
par2s = {
    "ny": 21,
    "nx": 11,
    "imag": 0,
    "dtype": "float32",
}  # overdetermined real single
par1sj = {"ny": 11, "nx": 11, "imag": 1j, "dtype": "complex64"}  # square imag single


@pytest.mark.parametrize("par", [(par1), (par2), (par1j)])
def test_overloads(par):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    returned operator is still of pylops LinearOperator type
    """
    diag = np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])
    Dop = Diagonal(diag, dtype=par["dtype"])

    # .H
    assert isinstance(Dop.H, LinearOperator)
    # negate
    assert isinstance(-Dop, LinearOperator)
    # multiply by scalar
    assert isinstance(2 * Dop, LinearOperator)
    # +
    assert isinstance(Dop + Dop, LinearOperator)
    # -
    assert isinstance(Dop - 2 * Dop, LinearOperator)
    # *
    assert isinstance(Dop * Dop, LinearOperator)
    # **
    assert isinstance(Dop**2, LinearOperator)


@pytest.mark.parametrize("par", [(par1), (par1j)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scaled(par, dtype):
    """Verify that _ScaledLinearOperator produces the correct type based
    on its inputs types
    """
    diag = np.arange(par["nx"], dtype=dtype) + par["imag"] * np.arange(
        par["nx"], dtype=dtype
    )
    Dop = Diagonal(diag, dtype=dtype)
    Sop = 3.0 * Dop
    S1op = -3.0 * Dop
    S2op = Dop * 3.0
    S3op = Dop * -3.0
    assert Sop.dtype == dtype
    assert S1op.dtype == dtype
    assert S2op.dtype == dtype
    assert S3op.dtype == dtype


@pytest.mark.parametrize(
    "par, scalar",
    [
        (par1s, 2),
        (par1s, 2.5),
        (par1s, -1.5),
        (par1sj, 2),
        (par1sj, 2.5),
        (par1sj, -1.5),
        (par1sj, 1 + 2j),
    ],
)
def test_scaled_adjoint_dtype(par, scalar):
    """Verify that the adjoint of a scaled single-precision operator keeps
    the dtype of the forward and is a valid adjoint
    """
    complexflag = 3 if par["imag"] else 0
    shape = (par["ny"], par["nx"])
    A = np.random.normal(0, 10, shape) + par["imag"] * np.random.normal(0, 10, shape)
    A = A.astype(par["dtype"])
    x = np.random.normal(0, 1, par["nx"]).astype(par["dtype"])
    y = np.random.normal(0, 1, par["ny"]).astype(par["dtype"])
    Op = MatrixMult(A, dtype=par["dtype"])
    for Sop in (scalar * Op, Op * scalar, -Op, Op / scalar):
        assert Sop.dtype == par["dtype"]
        assert Sop.matvec(x).dtype == par["dtype"]
        assert Sop.rmatvec(y).dtype == par["dtype"]
        assert Sop.rmatmat(y[:, None]).dtype == par["dtype"]
        assert Sop.H.matvec(y).dtype == par["dtype"]
        assert Sop.H.rmatvec(x).dtype == par["dtype"]
        # loosened tolerances for single precision
        assert dottest(
            Sop,
            par["ny"],
            par["nx"],
            rtol=1e-4,
            atol=1e-5,
            complexflag=complexflag,
            backend=backend,
        )
        assert dottest(
            Sop.H,
            par["nx"],
            par["ny"],
            rtol=1e-4,
            atol=1e-5,
            complexflag=complexflag,
            backend=backend,
        )


def test_scaled_adjoint_dtype_solver():
    """Verify that a solver applied to a scaled single-precision operator
    returns a solution with the dtype of the operator and the scaling of
    the solution
    """
    A = np.random.normal(0, 1, (par2s["ny"], par2s["nx"])).astype(par2s["dtype"])
    y = np.random.normal(0, 1, par2s["ny"]).astype(par2s["dtype"])
    Op = MatrixMult(A, dtype=par2s["dtype"])
    x = pylops.optimization.basic.cgls(Op, y, niter=3)[0]
    xs = pylops.optimization.basic.cgls(2 * Op, y, niter=3)[0]
    assert x.dtype == par2s["dtype"]
    assert xs.dtype == par2s["dtype"]
    assert_array_almost_equal(x, 2 * xs, decimal=5)


@pytest.mark.parametrize("par", [(par1), (par2), (par1j)])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("scalar", [2, 2.0])
def test_scalar_division(par, stacked, scalar):
    """Verify that dividing by a scalar scales the operator, like ``Op * (1 / a)``,
    instead of solving ``a = Op x``
    """
    shape = (par["ny"], par["nx"])
    A = np.random.normal(0, 10, shape) + par["imag"] * np.random.normal(0, 10, shape)
    x = np.ones(par["nx"]) + par["imag"] * np.ones(par["nx"])
    Mop = MatrixMult(A, dtype=par["dtype"])
    # an explicit operator (MatrixMult) and one that is not (VStack)
    Op = VStack([Mop]) if stacked else Mop
    Sop = Op / scalar
    assert isinstance(Sop, LinearOperator)
    assert Sop.shape == Op.shape
    assert_array_almost_equal(Sop @ x, (Op @ x) / 2, decimal=6)


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_dtype_normalization(par):
    """Verify that dtype is always stored as a numpy dtype (also when
    provided as a string) and that it is correctly inferred when combining
    operators
    """
    diag = (np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])).astype(
        par["dtype"]
    )
    Dop = Diagonal(diag, dtype=par["dtype"])
    assert isinstance(Dop.dtype, npp.dtype)
    assert Dop.dtype == npp.dtype(par["dtype"])

    # dtype assigned after operator creation
    D1op = Diagonal(diag, dtype=par["dtype"])
    D1op.dtype = "complex128"
    assert isinstance(D1op.dtype, npp.dtype)
    assert D1op.dtype == npp.dtype("complex128")

    # dtype inference from operators with string dtype (Shift overwrites
    # its dtype after creation)
    Sop = Shift(par["nx"], 1.5, real=False, dtype=par["dtype"])
    assert isinstance(Sop.dtype, npp.dtype)
    assert _get_dtype([Dop, Sop]) == npp.dtype(par["dtype"])
    assert _get_dtype([], ["float32", par["dtype"]]) == npp.dtype(par["dtype"])
    for Op in (HStack([Dop, Sop]), VStack([Dop, Sop]), BlockDiag([Dop, Sop])):
        assert isinstance(Op.dtype, npp.dtype)
        assert Op.dtype == npp.dtype(par["dtype"])


def test_dtype_default():
    """Verify that dtype defaults to float64 when not provided (also
    overwriting a dtype set before calling super().__init__)
    """

    # dtype not provided
    Lop = LinearOperator(shape=(10, 20), dtype=None)
    assert isinstance(Lop.dtype, npp.dtype)
    assert Lop.dtype == npp.dtype("float64")
    assert "dtype=float64" in repr(Lop)

    # dtype set to None after operator creation
    Lop.dtype = None
    assert Lop.dtype == npp.dtype("float64")


def test_scipyop():
    """Verify interaction between pylops and scipy Linear operators"""

    class spDiag(spLinearOperator):
        def __init__(self, x):
            self.x = x
            self.shape = (len(x), len(x))
            self.dtype = x.dtype

        def _matvec(self, x):
            return x * self.x

        def _rmatvec(self, x):
            return x * self.x

    Dop = Diagonal(np.ones(5))
    Dspop = spDiag(2 * np.ones(5))

    # sum pylops to scipy linear ops
    assert isinstance(Dop + Dspop, LinearOperator)

    # multiply pylops to scipy linear ops
    assert isinstance(Dop * Dspop, LinearOperator)


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_dense(par):
    """Dense matrix representation of square matrix"""
    diag = np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])
    D = np.diag(diag)
    Dop = Diagonal(diag, dtype=par["dtype"])
    assert_array_equal(Dop.todense(), D)


@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_dense_skinny(par):
    """Dense matrix representation of skinny matrix"""
    diag = np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])
    D = np.diag(diag)
    Dop = Diagonal(diag, dtype=par["dtype"])
    Zop = Zero(par["nx"], 3, dtype=par["dtype"])
    Op = HStack([Dop, Zop])
    OOp = np.hstack((D, np.zeros((par["nx"], 3))))
    assert_array_equal(Op.todense(backend=backend), OOp)


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.parametrize("par", [(par1), (par2), (par1j)])
def test_sparse(par):
    """Sparse matrix representation"""
    diag = np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])
    D = np.diag(diag)
    Dop = Diagonal(diag, dtype=par["dtype"])
    S = Dop.tosparse()
    assert_array_equal(S.toarray(), D)


@pytest.mark.parametrize("par", [(par1), (par2), (par1j)])
def test_eigs_lobpcg_failures(par):
    """Fail uselobpcg when the operator is not symmetric or
    when neigs is too large to avoid lobpcg dense solver
    """
    nx = 10 * par["nx"]

    # lobpcg cannot be used for non-symmetric explicit operators (also when
    # all eigenvalues are requested and the dense solver would be used)
    Op = MatrixMult(np.diag(np.arange(nx, 0.0, -1.0)), dtype=np.dtype(par["dtype"]))
    for neigs in (2, nx - 1, None):
        with pytest.raises(ValueError, match="non real-symmetric or complex-hermitian"):
            Op.eigs(neigs=neigs, symmetric=False, uselobpcg=True, backend=backend)

    # lobpcg cannot be used for non-symmetric linear operators
    Op = Diagonal(np.arange(nx, 0, -1), dtype=par["dtype"])
    with pytest.raises(ValueError, match="non real-symmetric or complex-hermitian"):
        Op.eigs(neigs=2, symmetric=False, uselobpcg=True, backend=backend)

    # lobpcg cannot be used when neigs is too large
    with pytest.raises(ValueError, match="requires the operator size"):
        Op.eigs(neigs=nx // 5 + 1, symmetric=True, uselobpcg=True, backend=backend)
    # constraints reduce the available size
    with pytest.raises(ValueError, match="number of constraints"):
        Op.eigs(
            neigs=nx // 5,
            symmetric=True,
            uselobpcg=True,
            Y=np.eye(nx, 5, dtype=par["dtype"]),
            backend=backend,
        )

    # lobpcg size check for non-square operators (based on number of columns)
    Op = VStack([Op, Zero(par["ny"], nx)])
    with pytest.raises(ValueError, match="uselobpcg=True requires the operator size"):
        Op.eigs(neigs=nx // 5 + 1, uselobpcg=True, backend=backend)
    with pytest.raises(ValueError, match="uselobpcg=True requires the operator size"):
        Op.eigs(
            neigs=nx // 5,
            uselobpcg=True,
            Y=np.eye(nx, 5, dtype=par["dtype"]),
            backend=backend,
        )


@pytest.mark.skipif(int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 0, reason="CuPy only")
@pytest.mark.parametrize("par", [(par1), (par1j)])
def test_eigs_cupy_nonsymmetric_failures(par):
    """Fail non-symmetric square operators with CuPy backend"""
    nx = 10 * par["nx"]
    diag = np.arange(nx, 0.0, -1.0)

    # explicit=True (limited number of eigenvalues)
    Op = MatrixMult(np.diag(diag), dtype=np.dtype(par["dtype"]))
    with pytest.raises(NotImplementedError, match="not available with CuPy"):
        Op.eigs(neigs=3, symmetric=False, backend="cupy")

    # explicit=False
    Op = Diagonal(diag, dtype=np.dtype(par["dtype"]))
    with pytest.raises(NotImplementedError, match="not available with CuPy"):
        Op.eigs(neigs=3, symmetric=False, backend="cupy")


@pytest.mark.parametrize("par", [(par1), (par1j)])
@pytest.mark.parametrize("symmetric", [True, False])
def test_eigs_square(par, symmetric):
    """Eigenvalues and conditioning number estimate of square
    diagonal matrix (note: by construction this is a symmetric
    matrix with real-valued entries but not hermitian with
    complex valued-entries)
    """
    if symmetric and par["imag"] != 0:
        pytest.skip(
            "Skip complex symmetric case: cannot have complex-valued diagonal entries"
        )
    if not symmetric and backend == "cupy":
        pytest.skip("Skip non-symmetric case for CuPy as eigs is missing")

    # increase matrix size to ensure converge of lobpcg dense solver
    nx = 10 * par["nx"]

    # explicit=True
    diag = np.arange(nx, 0.0, -1.0) + par["imag"] * np.arange(nx, 0.0, -1.0)
    Op = MatrixMult(np.diag(diag), dtype=np.dtype(par["dtype"]))

    eigs = Op.eigs(symmetric=symmetric, backend=backend)  # all
    assert_array_almost_equal(eigs, diag, decimal=3)

    eigs = Op.eigs(neigs=3, symmetric=symmetric, backend=backend)  # top-k
    assert_array_almost_equal(eigs, diag[:3], decimal=3)

    # neigs equal to size of operator returns all eigenvalues
    eigs = Op.eigs(neigs=nx, symmetric=symmetric, backend=backend)
    assert_array_almost_equal(eigs, diag, decimal=3)

    if backend == "numpy":
        # neigs equal to size of operator minus one (dense solver with
        # selection based on which for symmetric=False, eigsh for
        # symmetric=True; CuPy's eigsh does not support which="SM",
        # which="BE", and sigma)
        eigs = Op.eigs(neigs=nx - 1, symmetric=symmetric, backend=backend)
        assert_array_almost_equal(eigs, diag[: nx - 1], decimal=3)
        eigs = Op.eigs(neigs=nx - 1, symmetric=symmetric, which="SM", backend=backend)
        assert_array_almost_equal(eigs, diag[1:], decimal=3)

        if symmetric:
            eigs = Op.eigs(neigs=nx - 1, symmetric=True, sigma=0.0, backend=backend)
            assert_array_almost_equal(eigs, diag[1:], decimal=3)
            eigs = Op.eigs(neigs=nx - 1, symmetric=True, which="BE", backend=backend)
            assert_array_almost_equal(
                eigs, np.concatenate((diag[: nx // 2], diag[nx // 2 + 1 :])), decimal=3
            )

        # CuPy cannot compute a single eigenvalue for square, non-symmetric matrix
        cond = Op.cond(backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    if symmetric:
        # lobpcg
        eigs = Op.eigs(
            neigs=3, symmetric=True, uselobpcg=True, niter=50, backend=backend
        )
        assert_array_almost_equal(eigs, diag[:3], decimal=3)

    # explicit=False
    Op = Diagonal(diag, dtype=np.dtype(par["dtype"]))

    if backend == "numpy":
        # CuPy cannot compute neigs-2 eigenvalues (seems to be
        # a bug in CuPy's eigsh)
        eigs = Op.eigs(symmetric=symmetric, backend=backend)
        assert eigs.size == nx - 2  # neigs=None is clamped to N-2 (no warning)
        assert_array_almost_equal(eigs, diag[: eigs.size], decimal=3)

        # neigs too large is clamped to N-1 for real symmetric operators
        # (eigsh) and N-2 otherwise (eigs) (with warning)
        neigsmax = nx - 1 if symmetric else nx - 2
        with pytest.warns(UserWarning, match="exceeds the number of columns"):
            eigs = Op.eigs(neigs=nx, symmetric=symmetric, backend=backend)
        assert eigs.size == neigsmax
        assert_array_almost_equal(eigs, diag[:neigsmax], decimal=3)

        # neigs equal to N-1 is allowed for real symmetric operators (eigsh)
        if symmetric:
            eigs = Op.eigs(neigs=nx - 1, symmetric=True, backend=backend)
            assert eigs.size == nx - 1
            assert_array_almost_equal(eigs, diag[: nx - 1], decimal=3)

    eigs = Op.eigs(neigs=3, symmetric=symmetric, backend=backend)  # top-k
    assert_array_almost_equal(eigs, diag[:3], decimal=3)

    if backend == "numpy":
        cond = Op.cond(backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    if symmetric:
        # lobpcg
        eigs1 = Op.eigs(
            neigs=3, symmetric=True, uselobpcg=True, niter=50, backend=backend
        )
        assert_array_almost_equal(eigs1, eigs, decimal=3)

        cond = Op.cond(uselobpcg=True, niter=100, backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)


@pytest.mark.parametrize("par", [(par1j)])
@pytest.mark.parametrize("explicit", [True, False])
def test_eigs_square_hermitian(par, explicit):
    """Eigenvalues and conditioning number estimate of complex-valued
    hermitian matrix with known (real-valued) eigenvalues
    """

    nx = 5 * par["nx"]

    # hermitian matrix A = U diag(eigs) U^H with U unitary
    U, _ = np.linalg.qr(
        np.random.normal(size=(nx, nx)) + 1j * np.random.normal(size=(nx, nx))
    )
    eigs_true = np.arange(nx, 0.0, -1.0)
    A = (U * eigs_true) @ np.conj(U.T)
    A = (A + np.conj(A.T)) / 2  # remove round-off asymmetry
    Op = MatrixMult(A, dtype=np.dtype(par["dtype"]))
    Op.explicit = explicit

    # hermitian solver
    if explicit:
        eigs = Op.eigs(symmetric=True, backend=backend)  # all
        assert_array_almost_equal(eigs, eigs_true, decimal=3)

    eigs = Op.eigs(neigs=3, symmetric=True, backend=backend)  # top-k
    assert_array_almost_equal(eigs, eigs_true[:3], decimal=3)

    if backend == "numpy":
        cond = Op.cond(symmetric=True, backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    # lobpcg
    if backend == "numpy":
        # CuPy cannot compute 2+ with lobpcg (seems to be
        # a bug in CuPy's lobpcg)
        eigs = Op.eigs(
            neigs=3, symmetric=True, uselobpcg=True, niter=100, backend=backend
        )
        assert_array_almost_equal(eigs, eigs_true[:3], decimal=3)

        # CuPy gives wrong answer (seems to be a bug in CuPy's lobpcg)
        cond = Op.cond(uselobpcg=True, niter=200, backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    # general solver (not available for CuPy)
    if backend == "numpy":
        eigs = Op.eigs(neigs=3, symmetric=False, backend=backend)
        assert_array_almost_equal(np.real(eigs), eigs_true[:3], decimal=3)
        assert_array_almost_equal(np.imag(eigs), np.zeros(3), decimal=3)


@pytest.mark.parametrize("par", [(par2), (par2j)])
def test_eigs_non_square(par):
    """Eigenvalues and conditioning number estimate of non-square matrix"""

    ny, nx = par["ny"], par["nx"]

    # explicit=True
    diag = np.arange(nx, 0.0, -1.0) + par["imag"] * np.arange(nx, 0.0, -1.0)
    Op = MatrixMult(
        np.vstack((np.diag(diag), np.zeros((ny - nx, nx)))),
        dtype=np.dtype(par["dtype"]),
    )

    eigs = Op.eigs(backend=backend)  # all
    assert_array_almost_equal(eigs, np.abs(diag)[: eigs.size], decimal=3)

    eigs = Op.eigs(neigs=3, backend=backend)  # top-k
    assert_array_almost_equal(eigs, np.abs(diag)[:3], decimal=3)

    # neigs equal to size of operator minus one
    if backend == "numpy":
        # CuPy cannot compute neigs-1 eigenvalues (seems to be
        # a bug in CuPy's eigsh)
        eigs = Op.eigs(neigs=nx - 1, backend=backend)
        assert_array_almost_equal(eigs, np.abs(diag)[: nx - 1], decimal=3)

    # use lobpcg
    if backend == "numpy":
        # CuPy cannot compute 2+ with lobpcg (seems to be
        # a bug in CuPy's lobpcg)
        eigs = Op.eigs(neigs=2, uselobpcg=True, niter=100, backend=backend)
        assert_array_almost_equal(eigs, np.abs(diag)[:2], decimal=3)

    if backend == "numpy":
        cond = Op.cond(backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    # explicit=False
    Op = Diagonal(diag, dtype=par["dtype"])
    Op = VStack([Op, Zero(ny - nx, nx)])

    if backend == "numpy":
        # CuPy cannot compute neigs-2 eigenvalues (seems to be
        # a bug in CuPy's eigsh)
        eigs = Op.eigs(backend=backend)
        assert_array_almost_equal(eigs, np.abs(diag)[: eigs.size], decimal=3)

    eigs = Op.eigs(neigs=3, backend=backend)  # top-k
    assert_array_almost_equal(eigs, np.abs(diag)[:3], decimal=3)

    if backend == "numpy":
        cond = Op.cond(backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)

    # use lobpcg
    if backend == "numpy":
        # CuPy cannot compute 2+ with lobpcg (seems to be
        # a bug in CuPy's lobpcg)
        eigs = Op.eigs(neigs=2, uselobpcg=True, niter=100, backend=backend)
        assert_array_almost_equal(eigs, np.abs(diag)[:2], decimal=3)

    if backend == "numpy":
        # CuPy gives wrong answer (seems to be a bug in CuPy's lobpcg)
        cond = Op.cond(uselobpcg=True, niter=200, backend=backend)
        assert_array_almost_equal(np.real(cond), nx, decimal=3)


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
def test_lipschitz(par):
    """Lipschitz constant (and its square) of a generic linear operator -
    compare against singular value decomposition"""
    M = np.random.normal(0.0, 1.0, par["ny"] * par["nx"]).reshape(
        par["ny"], par["nx"]
    ) + par["imag"] * np.random.normal(0.0, 1.0, (par["ny"], par["nx"]))
    Op = MatrixMult(M, dtype=par["dtype"])

    lip = Op.lipschitz(backend=backend)
    lip_dense = np.linalg.svd(M, compute_uv=False)[0]
    assert lip == pytest.approx(float(lip_dense))

    # VStack with Zero operator
    Op1 = VStack([Op, Zero(par["ny"], par["nx"])])

    lip = Op1.lipschitz(backend=backend)
    assert lip == pytest.approx(float(lip_dense))


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
def test_conj(par):
    """Complex conjugation operator"""
    M = 1j * np.ones((par["ny"], par["nx"]))
    Op = MatrixMult(M, dtype=np.complex128)
    Opconj = Op.conj()

    x = np.arange(par["nx"]) + par["imag"] * np.arange(par["nx"])
    y = Opconj * x

    # forward
    assert_array_almost_equal(Opconj * x, np.dot(M.conj(), x))

    # adjoint
    assert_array_almost_equal(Opconj.H * y, np.dot(M.T, y))


@pytest.mark.parametrize("par", [(par1), (par2)])
def test_apply_columns_explicit(par):
    """Apply columns to explicit and non-explicit operator"""
    M = np.ones((par["ny"], par["nx"]))
    Mop = MatrixMult(M, dtype=par["dtype"])
    M1op = MatrixMult(M, dtype=par["dtype"])
    M1op.explicit = False
    cols = np.sort(np.random.permutation(np.arange(par["nx"]))[: par["nx"] // 2])

    Mcols = M[:, cols]
    Mcolsop = Mop.apply_columns(cols)
    M1colsop = M1op.apply_columns(cols)

    x = np.arange(len(cols))
    y = np.arange(par["ny"])

    # forward
    assert_array_almost_equal(Mcols @ x, Mcolsop.matvec(x))
    assert_array_almost_equal(Mcols @ x, M1colsop.matvec(x))

    # adjoint
    assert_array_almost_equal(Mcols.T @ y, Mcolsop.rmatvec(y))
    assert_array_almost_equal(Mcols.T @ y, M1colsop.rmatvec(y))


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
def test_realimag(par):
    """Real/imag extraction"""
    M = np.random.normal(0, 1, (par["ny"], par["nx"])) + 1j * np.random.normal(
        0, 1, (par["ny"], par["nx"])
    )
    Op = MatrixMult(M, dtype=np.complex128)

    Opr = Op.toreal()
    Opi = Op.toimag()

    # forward
    x = np.arange(par["nx"])
    y = Op * x
    yr = Opr * x
    yi = Opi * x

    assert_array_equal(np.real(y), yr)
    assert_array_equal(np.imag(y), yi)

    # adjoint
    y = np.arange(par["ny"]) + 1j * np.arange(par["ny"])
    x = Op.H * y
    xr = Opr.H * y
    xi = Opi.H * y

    assert_array_equal(np.real(x), xr)
    assert_array_equal(np.imag(x), -xi)


@pytest.mark.parametrize("par", [(par1j)])
@pytest.mark.parametrize("complexflag", [0, 1, 2, 3])
def test_rlinear(par, complexflag):
    """R-linear"""
    if np.dtype(par["dtype"]).kind == "c":
        M = (
            np.random.randn(par["ny"], par["nx"])
            + 1j * np.random.randn(par["ny"], par["nx"])
        ).astype(par["dtype"])
    else:
        M = np.random.randn(par["ny"], par["nx"]).astype(par["dtype"])

    OpM = MatrixMult(M, dtype=par["dtype"])
    OpR_left = Real(par["ny"], dtype=par["dtype"])
    OpR_right = Real(par["nx"], dtype=par["dtype"])

    Op_left = OpR_left * OpM
    Op_right = OpM * OpR_right

    assert Op_left.clinear is False
    assert Op_right.clinear is False

    # forward
    x = np.random.randn(par["nx"])
    y_left = Op_left * x
    y_right = Op_right * x

    assert_array_equal(np.real(M @ x), y_left)
    assert_array_equal(M @ np.real(x), y_right)

    # adjoint (dot product test)
    assert dottest(
        Op_left, par["ny"], par["nx"], complexflag=complexflag, backend=backend
    )
    assert dottest(
        Op_right, par["ny"], par["nx"], complexflag=complexflag, backend=backend
    )


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
def test_copy_dims_dimsd(par):
    """Apply various overloaded operators (.H, -, +, *) and ensure that the
    dims and dimsd properties are propagated
    """
    Dy = FirstDerivative((par["ny"], par["nx"]), axis=0)
    Dx = FirstDerivative((par["ny"], par["nx"]), axis=-1)
    dims = (par["ny"], par["nx"])
    dimsd = (par["ny"], par["nx"])
    dimsd_sym = (2 * par["ny"] - 1, par["nx"])
    S = Symmetrize(dims, axis=0)

    # .H
    assert S.H.dims == dimsd_sym
    assert S.H.dimsd == dims
    # .T
    assert S.T.dims == dimsd_sym
    assert S.T.dimsd == dims
    # negate
    assert (-Dx).dims == dims
    assert (-Dx).dimsd == dimsd
    # multiply by scalar
    assert (2 * Dx).dims == dims
    assert (2 * Dx).dimsd == dimsd
    assert (Dx * 2).dims == dims
    assert (Dx * 2).dimsd == dimsd
    # +
    assert (Dx + Dy).dims == dims
    assert (Dx + Dy).dimsd == dimsd
    # -
    assert (Dx - 2 * Dy).dims == dims
    assert (Dx - 2 * Dy).dimsd == dimsd
    # *
    assert (S @ Dx).dims == dims
    assert (S @ Dx).dimsd == dimsd_sym
    # **
    assert (Dx**3).dims == dims
    assert (Dx**3).dimsd == dimsd


@pytest.mark.parametrize("par", [(par1), (par2), (par1j), (par2j)])
def test_non_flattened_arrays(par):
    """Apply operators on arrays which are not 1D."""
    dims = (par["ny"], par["nx"])
    D = FirstDerivative(dims, axis=-1)
    S = Symmetrize(dims, axis=0)

    x_nd = np.random.randn(*dims)
    x_1d = x_nd.ravel()
    k = 4
    X_nd = np.repeat(x_nd[..., np.newaxis], k, axis=-1)
    X_1d = np.repeat(x_1d[..., np.newaxis], k, axis=-1)
    Y_D = np.empty((*D.dimsd, k))
    Y_S = np.empty((*S.dimsd, k))

    for i in range(k):
        Y_D[..., i] = D @ x_nd
        Y_S[..., i] = S @ D @ x_nd

    assert_array_equal((D @ x_1d).reshape(D.dimsd), D @ x_nd)
    assert_array_equal((S @ D @ x_1d).reshape(S.dimsd), S @ D @ x_nd)
    assert_array_equal(Y_D, D @ X_nd)
    assert_array_equal(Y_D, (D @ X_1d).reshape((*D.dimsd, -1)))
    assert_array_equal(Y_S, S @ D @ X_nd)
    assert_array_equal(Y_S, (S @ D @ X_1d).reshape((*S.dimsd, -1)))

    with pylops.disabled_ndarray_multiplication():
        with pytest.raises(ValueError, match="only be applied to 1d"):
            D @ x_nd
        with pytest.raises(ValueError, match="only be applied to 1d"):
            D @ X_nd


@pytest.mark.parametrize("par", [(par1), (par2j)])
def test_counts(par):
    """Assess counters and the associated reset method"""
    A = np.ones((par["ny"], par["nx"])) + par["imag"] * np.ones((par["ny"], par["nx"]))
    Aop = MatrixMult(A, dtype=par["dtype"])

    _ = Aop.matvec(np.ones(par["nx"]))
    _ = Aop.matvec(np.ones(par["nx"]))
    _ = Aop.rmatvec(np.ones(par["ny"]))
    _ = Aop @ np.ones(par["nx"])

    _ = Aop.rmatmat(np.ones((par["ny"], 2)))
    _ = Aop.matmat(np.ones((par["nx"], 2)))
    _ = Aop.rmatmat(np.ones((par["ny"], 2)))

    assert Aop.matvec_count == 3
    assert Aop.rmatvec_count == 1
    assert Aop.matmat_count == 1
    assert Aop.rmatmat_count == 2

    # reset
    Aop.reset_count()
    assert Aop.matvec_count == 0
    assert Aop.rmatvec_count == 0
    assert Aop.matmat_count == 0
    assert Aop.rmatmat_count == 0


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.parametrize("par", [(par1), (par1j), (par2), (par2j)])
@pytest.mark.parametrize("parallel_kind", ["multiproc", "multithread"])
def test_matmat_multiproc_multithread(par, parallel_kind):
    """Single and multiprocess/multithreading consistency for matmat/rmatmat"""
    dtype = np.empty(0, dtype=par["dtype"]).real.dtype

    # create pool
    nproc = 2
    if parallel_kind == "multiproc":
        pool = mp.Pool(processes=nproc)
    else:
        pool = mt.ThreadPoolExecutor(max_workers=nproc)

    M = np.random.normal(0, 10, (par["ny"], par["nx"])).astype(dtype) + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype(dtype)
    x = np.ones((par["nx"], 4), dtype=dtype) + par["imag"] * np.ones(
        (par["nx"], 4), dtype=dtype
    )
    y = np.ones((par["ny"], 4), dtype=dtype) + par["imag"] * np.ones(
        (par["ny"], 4), dtype=dtype
    )

    Mop = MatrixMult(M, dtype=par["dtype"])

    # forward
    assert_array_almost_equal(
        Mop.matmat(x),
        Mop.matmat(x, pool=pool),
        decimal=3 if dtype == np.float32 else 8,
    )
    # adjoint
    assert_array_almost_equal(
        Mop.rmatmat(y),
        Mop.rmatmat(y, pool=pool),
        decimal=3 if dtype == np.float32 else 8,
    )

    # close pool
    if parallel_kind == "multiproc":
        pool.close()
        pool.join()
    else:
        pool.shutdown()


@pytest.mark.skipif(
    int(os.environ.get("TEST_CUPY_PYLOPS", 0)) == 1, reason="Not CuPy enabled"
)
@pytest.mark.parametrize("par", [(par1), (par1j), (par2), (par2j)])
@pytest.mark.parametrize("parallel_kind", ["multiproc", "multithread"])
def test_matmat_sparse_multiproc_multithread(par, parallel_kind):
    """Single and multiprocess/multithreading consistency for matmat/rmatmat
    with sparse X"""
    dtype = np.empty(0, dtype=par["dtype"]).real.dtype

    # create pool
    nproc = 2
    if parallel_kind == "multiproc":
        pool = mp.Pool(processes=nproc)
    else:
        pool = mt.ThreadPoolExecutor(max_workers=nproc)

    M = np.random.normal(0, 10, (par["ny"], par["nx"])).astype(dtype) + par[
        "imag"
    ] * np.random.normal(0, 10, (par["ny"], par["nx"])).astype(dtype)
    x = np.zeros((par["nx"], 4), dtype=dtype) + par["imag"] * np.zeros(
        (par["nx"], 4), dtype=dtype
    )
    y = np.zeros((par["ny"], 4), dtype=dtype) + par["imag"] * np.zeros(
        (par["ny"], 4), dtype=dtype
    )
    for ix in range(par["nx"]):
        x[ix, np.random.randint(0, 4)] = 1.0 + par["imag"] * 1.0
    for iy in range(par["ny"]):
        y[iy, np.random.randint(0, 4)] = 1.0 + par["imag"] * 1.0
    x = csr_matrix(x)
    y = csr_matrix(y)

    Mop = MatrixMult(M, dtype=par["dtype"])

    # forward
    assert_array_almost_equal(
        Mop.matmat(x),
        Mop.matmat(x, pool=pool),
        decimal=3 if dtype == np.float32 else 8,
    )
    # adjoint
    assert_array_almost_equal(
        Mop.rmatmat(y),
        Mop.rmatmat(y, pool=pool),
        decimal=3 if dtype == np.float32 else 8,
    )

    # close pool
    if parallel_kind == "multiproc":
        pool.close()
        pool.join()
    else:
        pool.shutdown()
