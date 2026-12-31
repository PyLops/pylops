__all__ = ["Kronecker"]

from typing import TYPE_CHECKING

import numpy as np

from pylops import MultiOperator
from pylops.orthogonaloperator import OrthogonalOperator, _product_orthogonality
from pylops.utils.backend import array_namespace, xp_capabilities
from pylops.utils.typing import ArrayT, DTypeLike, Tparallel_kind

if TYPE_CHECKING:
    from pylops.linearoperator import LinearOperator


@xp_capabilities(
    reason="serial mode (nproc=1) supports Array API; multiproc/multithread use numpy"
)
class Kronecker(MultiOperator, OrthogonalOperator):
    r"""Kronecker operator.

    Perform Kronecker product of two operators. Note that the combined operator
    is never created explicitly, rather the product of this operator with the
    model vector is performed in forward mode, or the product of the adjoint of
    this operator and the data vector in adjoint mode.

    Parameters
    ----------
    Op1 : :obj:`pylops.LinearOperator`
        First operator
    Op2 : :obj:`pylops.LinearOperator`
        Second operator
    dtype : :obj:`str`, optional
        Type of elements in input array.
    nproc : :obj:`int`, optional
        .. versionadded:: 2.9.0

        Number of processes/threads used to evaluate the N operators in parallel
        using ``multiprocessing``/``concurrent.futures``. If ``nproc=1``, work in serial mode.
    parallel_kind : :obj:`str`, optional
        .. versionadded:: 2.9.0

        Parallelism kind when ``nproc>1``. Can be ``multiproc`` (using
        :mod:`multiprocessing`) or ``multithread`` (using
        :class:`concurrent.futures.ThreadPoolExecutor`). Defaults
        to ``multiproc``.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    Op1H : :obj:`pylops.LinearOperator`
        Adjoint of first operator
    Op2H : :obj:`pylops.LinearOperator`
        Adjoint of second operator
    shape : :obj:`tuple`
        Operator shape.
    ortkind : :obj:`str` or :obj:`None`
        Orthogonality kind

    Notes
    -----
    The Kronecker product (denoted with :math:`\otimes`) is an operation
    on two operators :math:`\mathbf{Op}_1` and :math:`\mathbf{Op}_2` of
    sizes :math:`\lbrack n_1 \times m_1 \rbrack` and
    :math:`\lbrack n_2 \times m_2 \rbrack` respectively, resulting in a
    block matrix of size :math:`\lbrack n_1 n_2 \times m_1 m_2 \rbrack`.

    .. math::

        \mathbf{Op}_1 \otimes \mathbf{Op}_2 = \begin{bmatrix}
            \text{Op}_1^{1,1} \mathbf{Op}_2   &  \ldots & \text{Op}_1^{1,m_1} \mathbf{Op}_2   \\
            \vdots                            &  \ddots & \vdots \\
            \text{Op}_1^{n_1,1} \mathbf{Op}_2 &  \ldots & \text{Op}_1^{n_1,m_1} \mathbf{Op}_2
        \end{bmatrix}

    The application of the resulting matrix to a vector :math:`\mathbf{x}` of
    size :math:`\lbrack m_1 m_2 \times 1 \rbrack` is equivalent to the
    application of the second operator :math:`\mathbf{Op}_2` to the rows of
    a matrix of size :math:`\lbrack m_2 \times m_1 \rbrack` obtained by
    reshaping the input vector :math:`\mathbf{x}`, followed by the application
    of the first operator to the transposed matrix produced by the first
    operator. In adjoint mode the same procedure is followed but the adjoint of
    each operator is used.

    Since :math:`(\mathbf{Op}_1 \otimes \mathbf{Op}_2)^H
    (\mathbf{Op}_1 \otimes \mathbf{Op}_2) = \mathbf{Op}_1^H \mathbf{Op}_1
    \otimes \mathbf{Op}_2^H \mathbf{Op}_2`, the Kronecker product of two
    instances of :class:`pylops.OrthogonalOperator` is orthogonal following the
    same rules as their product (see :meth:`pylops.OrthogonalOperator.dot`).
    Operators that act on real-valued inputs only (``clinear=False``) are
    treated as not orthogonal.

    """

    def __init__(
        self,
        Op1: "LinearOperator",
        Op2: "LinearOperator",
        nproc: int = 1,
        parallel_kind: Tparallel_kind = "multiproc",
        dtype: DTypeLike = "float64",
        name: str = "K",
    ) -> None:
        self.Op1 = Op1
        self.Op2 = Op2
        self.Op1H = self.Op1.H
        self.Op2H = self.Op2.H

        # define kind of orthogonality: operators acting on real inputs only
        # cannot be safely applied to the (complex) output of the other one
        ortkind1, ortkind2 = (
            Op.ortkind if isinstance(Op, OrthogonalOperator) and Op.clinear else None
            for Op in (Op1, Op2)
        )
        self.ortkind = _product_orthogonality(ortkind1, ortkind2)

        # create pool for multithreading / multiprocessing
        self._setup_pool(nproc, parallel_kind=parallel_kind)

        shape = (
            self.Op1.shape[0] * self.Op2.shape[0],
            self.Op1.shape[1] * self.Op2.shape[1],
        )
        super().__init__(dtype=np.dtype(dtype), shape=shape, name=name)

    def _matvec(self, x: ArrayT) -> ArrayT:
        xp = array_namespace(x)
        x_2d = xp.reshape(x, (self.Op1.shape[1], self.Op2.shape[1]))
        y: ArrayT = self.Op2.matmat(x_2d.T, pool=self.pool).T
        z: ArrayT = self.Op1.matmat(y, pool=self.pool)
        return xp.reshape(z, (-1,))

    def _rmatvec(self, x: ArrayT) -> ArrayT:
        xp = array_namespace(x)
        x_2d = xp.reshape(x, (self.Op1.shape[0], self.Op2.shape[0]))
        y: ArrayT = self.Op2H.matmat(x_2d.T, pool=self.pool).T
        z: ArrayT = self.Op1H.matmat(y, pool=self.pool)
        return xp.reshape(z, (-1,))
