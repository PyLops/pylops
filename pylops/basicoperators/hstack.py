__all__ = ["HStack"]

from collections.abc import Sequence
from multiprocessing.pool import Pool

import numpy as np
from scipy.sparse.linalg._interface import (
    LinearOperator as spLinearOperator,
)

from pylops import LinearOperator, MultiOperator
from pylops._multioperator import _matvec_rmatvec_map, _matvec_rmatvec_map_mt
from pylops.basicoperators import MatrixMult, Zero
from pylops.utils import deps
from pylops.utils._internal import _get_dtype
from pylops.utils.backend import (
    array_concat,
    array_zeros,
    get_array_module,
    get_module,
    inplace_add,
    inplace_set,
    xp_capabilities,
)
from pylops.utils.typing import NDArray, Tinoutengine, Tparallel_kind


@xp_capabilities(
    reason="serial mode (nproc=1) supports Array API; multiproc/multithread use numpy"
)
class HStack(MultiOperator):
    r"""Horizontal stacking.

    Stack a set of N linear operators horizontally. Note that in case
    one or more operators are filled with zeros, it is recommended to use
    the :py:class:`pylops.Zero` operator instead of e.g.,
    :py:class:`pylops.MatrixMult` with a matrix of zeros, as the former will
    be simply by-passed both in the forward and adjoint steps.


    Parameters
    ----------
    ops : :obj:`list`
        Linear operators to be stacked. Alternatively,
        :obj:`numpy.ndarray` or :obj:`scipy.sparse` matrices can be passed
        in place of one or more operators.
    nproc : :obj:`int`, optional
        Number of processes/threads used to evaluate the N operators in parallel
        using ``multiprocessing``/``concurrent.futures``. If ``nproc=1``, work in serial mode.
    forceflat : :obj:`bool`, optional
        .. versionadded:: 2.2.0

        Force an array to be flattened after matvec.
    inoutengine : :obj:`tuple`, optional
        .. versionadded:: 2.4.0

        Type of output vectors of `matvec` and `rmatvec. If ``None``, this is
        inferred directly from the input vectors. Note that this is ignored
        if ``nproc>1``.
    parallel_kind : :obj:`str`, optional
        .. versionadded:: 2.6.0

        Parallelism kind when ``nproc>1``. Can be ``multiproc`` (using
        :mod:`multiprocessing`) or ``multithread`` (using
        :class:`concurrent.futures.ThreadPoolExecutor`). Defaults
        to ``multiproc``.
    dtype : :obj:`str`, optional
        Type of elements in input array.

    Attributes
    ----------
    nops : :obj:`int`
        Number of rows of the full operator (rows of each block).
    mops : :obj:`int`
        Number of columns of the full operator (sum of columns of each block).
    mmops : :obj:`numpy.ndarray`
        Cumulative sum of columns of each block, with a leading zero.
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    pool : :obj:`multiprocessing.Pool` or :obj:`concurrent.futures.ThreadPoolExecutor` or :obj:`None`
        Pool of workers used to evaluate the N operators in parallel.
        When ``nproc=1``, no pool is created (i.e., ``pool=None``).
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    ValueError
        If ``ops`` have different number of columns

    Notes
    -----
    An horizontal stack of N linear operators is created such as its
    application in forward mode leads to

    .. math::
        \begin{bmatrix}
            \mathbf{L}_{1} & \mathbf{L}_{2} & \ldots & \mathbf{L}_{N}
        \end{bmatrix}
        \begin{bmatrix}
            \mathbf{x}_{1}  \\
            \mathbf{x}_{2}  \\
            \vdots     \\
            \mathbf{x}_{N}
        \end{bmatrix} =
        \mathbf{L}_{1} \mathbf{x}_1 + \mathbf{L}_{2} \mathbf{x}_2 +
        \ldots + \mathbf{L}_{N} \mathbf{x}_N

    while its application in adjoint mode leads to

    .. math::
        \begin{bmatrix}
            \mathbf{L}_{1}^H  \\
            \mathbf{L}_{2}^H  \\
            \vdots     \\
            \mathbf{L}_{N}^H
        \end{bmatrix}
        \mathbf{y} =
        \begin{bmatrix}
            \mathbf{L}_{1}^H \mathbf{y}  \\
            \mathbf{L}_{2}^H \mathbf{y}  \\
            \vdots     \\
            \mathbf{L}_{N}^H \mathbf{y}
        \end{bmatrix} =
        \begin{bmatrix}
            \mathbf{x}_{1}  \\
            \mathbf{x}_{2}  \\
            \vdots     \\
            \mathbf{x}_{N}
        \end{bmatrix}

    """

    def __init__(
        self,
        ops: Sequence[LinearOperator],
        nproc: int = 1,
        forceflat: bool | None = None,
        inoutengine: Tinoutengine | None = None,
        parallel_kind: Tparallel_kind = "multiproc",
        dtype: str | None = None,
    ) -> None:
        # identify dimensions
        self.ops = ops
        mops = np.zeros(len(ops), dtype=int)
        for iop, oper in enumerate(ops):
            if not isinstance(oper, (LinearOperator, spLinearOperator)):
                self.ops[iop] = MatrixMult(oper, dtype=oper.dtype)
            mops[iop] = self.ops[iop].shape[1]
        self.mops = int(mops.sum())
        nops = [oper.shape[0] for oper in self.ops]
        if len(set(nops)) > 1:
            msg = "Operators have different number of rows"
            raise ValueError(msg)
        self.nops = int(nops[0])
        self.mmops = np.insert(np.cumsum(mops), 0, 0)
        # define dimsd (check if all operators have the same,
        # otherwise make same as self.nops and forceflat=True)
        dimsd = [op.dimsd for op in self.ops]
        if len(set(dimsd)) == 1:
            dimsd = dimsd[0]
        else:
            dimsd = (self.nops,)
            forceflat = True

        # create pool for multithreading / multiprocessing
        self._setup_pool(nproc, parallel_kind=parallel_kind)

        self.inoutengine = inoutengine
        dtype = _get_dtype(self.ops) if dtype is None else np.dtype(dtype)
        clinear = all([getattr(oper, "clinear", True) for oper in self.ops])
        super().__init__(
            dtype=dtype,
            shape=(self.nops, self.mops),
            dimsd=dimsd,
            clinear=clinear,
            forceflat=forceflat,
        )

    def _matvec_serial(self, x: NDArray) -> NDArray:
        ncp = (
            get_array_module(x)
            if self.inoutengine is None
            else get_module(self.inoutengine[0])
        )
        if deps.array_api_enabled:
            y = None
            for iop, oper in enumerate(self.ops):
                if not isinstance(oper, Zero):
                    res = ncp.reshape(
                        oper.matvec(x[self.mmops[iop] : self.mmops[iop + 1]]), (-1,)
                    )
                    y = res if y is None else y + res
            if y is None:
                return array_zeros(x, self.nops, dtype=self.dtype)
            return y
        y = ncp.zeros(self.nops, dtype=self.dtype)
        for iop, oper in enumerate(self.ops):
            if not isinstance(oper, Zero):
                y = inplace_add(
                    ncp.reshape(
                        oper.matvec(x[self.mmops[iop] : self.mmops[iop + 1]]), (-1,)
                    ),
                    y,
                    slice(None, None),
                )
        return y

    def _rmatvec_serial(self, x: NDArray) -> NDArray:
        ncp = (
            get_array_module(x)
            if self.inoutengine is None
            else get_module(self.inoutengine[1])
        )
        if deps.array_api_enabled:
            ys = [
                array_zeros(x, int(oper.shape[1]), dtype=self.dtype)
                if isinstance(oper, Zero)
                else ncp.reshape(oper.rmatvec(x), (-1,))
                for oper in self.ops
            ]
            return array_concat(ys, axis=0)
        y = ncp.zeros(self.mops, dtype=self.dtype)
        for iop, oper in enumerate(self.ops):
            if not isinstance(oper, Zero):
                y = inplace_set(
                    ncp.reshape(oper.rmatvec(x), (-1,)),
                    y,
                    slice(self.mmops[iop], self.mmops[iop + 1]),
                )
        return y

    def _matvec_multiproc(self, x: NDArray) -> NDArray:
        assert isinstance(self.pool, Pool)
        ys = self.pool.starmap(
            _matvec_rmatvec_map,
            [
                (oper._matvec, x[self.mmops[iop] : self.mmops[iop + 1]])
                for iop, oper in enumerate(self.ops)
            ],
        )
        y = np.sum(ys, axis=0)
        return y

    def _rmatvec_multiproc(self, x: NDArray) -> NDArray:
        assert isinstance(self.pool, Pool)
        ys = self.pool.starmap(
            _matvec_rmatvec_map,
            [(oper._rmatvec, x) for iop, oper in enumerate(self.ops)],
        )
        y = np.hstack(ys)
        return y

    def _matvec_multithread(self, x: NDArray) -> NDArray:
        assert self.pool is not None
        y = np.zeros(self.nops, dtype=self.dtype)
        list(
            self.pool.map(
                lambda args: _matvec_rmatvec_map_mt(*args),
                [
                    (
                        oper._matvec,
                        x[self.mmops[iop] : self.mmops[iop + 1]],
                        y,
                        self.lock,
                    )
                    for iop, oper in enumerate(self.ops)
                ],
            )
        )
        return y

    def _rmatvec_multithread(self, x: NDArray) -> NDArray:
        assert self.pool is not None
        ys = list(
            self.pool.map(
                lambda args: _matvec_rmatvec_map(*args),
                [(oper._rmatvec, x) for iop, oper in enumerate(self.ops)],
            )
        )
        y = np.hstack(ys)
        return y
