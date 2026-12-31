__all__ = ["Fredholm1"]

import numpy as np
from array_api_compat import device as _array_device

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils.backend import (
    array_namespace,
    get_array_module,
    inplace_set,
    xp_capabilities,
)
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayT, DTypeLike, NDArray


@xp_capabilities(
    reason="Array API supported with usematmul=True; usematmul=False uses a Python loop with inplace_set"
)
class Fredholm1(LinearOperator):
    r"""Fredholm integral of first kind.

    Implement a multi-dimensional Fredholm integral of first kind. Note that if
    the integral is two dimensional, this can be directly implemented using
    :class:`pylops.MatrixMult`. A multi-dimensional
    Fredholm integral can be performed as a :class:`pylops.BlockDiag`
    operator of a series of :class:`pylops.MatrixMult`. However,
    here we take advantage of the structure of the kernel and perform it in a
    more efficient manner.

    Parameters
    ----------
    G : :obj:`numpy.ndarray`
        Multi-dimensional convolution kernel of size
        :math:`[n_{\text{slice}} \times n_x \times n_y]`
    nz : :obj:`int`, optional
        Additional dimension of model
    saveGt : :obj:`bool`, optional
        Save ``G`` and ``G.H`` to speed up the computation of adjoint
        (``True``) or create ``G.H`` on-the-fly (``False``)
        Note that ``saveGt=True`` will double the amount of required memory
    usematmul : :obj:`bool`, optional
        Use :func:`numpy.matmul` (``True``) or for-loop with :func:`numpy.dot`
        (``False``). As it is not possible to define which approach is more
        performant (this is highly dependent on the size of ``G`` and input
        arrays as well as the hardware used in the computation), we advise users
        to time both methods for their specific problem prior to making a
        choice.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    nsl :pylops/signalprocessing/fredholm1.py  :obj:`int`
        Number of slices (first dimension of ``G``)
    nx : :obj:`int`
        Number of samples in ``x`` (second dimension of ``G``)
    ny : :obj:`int`
        Number of samples in ``y`` (third dimension of ``G``)
    GT : :obj:`numpy.ndarray`
        Adjoint of ``G`` (only if ``saveGt=True``)
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.

    Notes
    -----
    A multi-dimensional Fredholm integral of first kind can be expressed as

    .. math::

        d(k, x, z) = \int{G(k, x, y) m(k, y, z) \,\mathrm{d}y}
        \quad \forall k=1,\ldots,n_{slice}

    on the other hand its adjoint is expressed as

    .. math::

        m(k, y, z) = \int{G^*(k, y, x) d(k, x, z) \,\mathrm{d}x}
        \quad \forall k=1,\ldots,n_{\text{slice}}

    In discrete form, this operator can be seen as a block-diagonal
    matrix multiplication:

    .. math::
        \begin{bmatrix}
            \mathbf{G}_{k=1}  & \mathbf{0}       &  \ldots & \mathbf{0} \\
            \mathbf{0}        & \mathbf{G}_{k=2} &  \ldots & \mathbf{0} \\
            \vdots            & \vdots           &  \ddots & \vdots        \\
            \mathbf{0}        & \mathbf{0}       &  \ldots & \mathbf{G}_{k=N}
        \end{bmatrix}
        \begin{bmatrix}
            \mathbf{m}_{k=1}  \\
            \mathbf{m}_{k=2}  \\
            \vdots            \\
            \mathbf{m}_{k=N}
        \end{bmatrix}

    """

    def __init__(
        self,
        G: NDArray,
        nz: int = 1,
        saveGt: bool = True,
        usematmul: bool = True,
        dtype: DTypeLike = "float64",
        name: str = "F",
    ) -> None:
        self.nz = nz
        self.nsl, self.nx, self.ny = G.shape
        dims = (self.nsl, self.ny, self.nz)
        dimsd = (self.nsl, self.nx, self.nz)
        super().__init__(dtype=np.dtype(dtype), dims=dims, dimsd=dimsd, name=name)

        self.G = G
        if saveGt:
            if deps.array_api_enabled:
                xp = array_namespace(G)
                self.GT = xp.conj(xp.permute_dims(G, (0, 2, 1)))
            else:
                self.GT = G.transpose((0, 2, 1)).conj()
        self.usematmul = usematmul

    @reshaped
    def _matvec(self, x: ArrayT) -> ArrayT:
        xp = array_namespace(x)
        if self.usematmul:
            res: ArrayT = xp.matmul(self.G, x)
            return res
        if deps.array_api_enabled:
            y: ArrayT = xp.zeros(
                (self.nsl, self.nx, self.nz),
                dtype=xp.result_type(self.G, x),
                device=_array_device(x),
            )
        else:
            y = get_array_module(x).zeros(
                (self.nsl, self.nx, self.nz), dtype=self.dtype
            )
        for isl in range(self.nsl):
            y = inplace_set(xp.matmul(self.G[isl, ...], x[isl, ...]), y, (isl, ...))
        return y

    def _rmatvec_matmul(self, xp, x: ArrayT) -> ArrayT:
        if hasattr(self, "GT"):
            y: ArrayT = xp.matmul(self.GT, x)
        else:
            xh = xp.conj(xp.permute_dims(x, (0, 2, 1)))
            y = xp.conj(xp.permute_dims(xp.matmul(xh, self.G), (0, 2, 1)))
        res: ArrayT = xp.reshape(y, (-1,))
        return res

    def _rmatvec_loop(self, xp, x: ArrayT) -> ArrayT:
        x_s = xp.reshape(x, (self.nsl, self.nx)) if self.nz == 1 else x
        ref = self.GT if hasattr(self, "GT") else self.G
        out_shape = (
            (self.nsl, self.ny) if self.nz == 1 else (self.nsl, self.ny, self.nz)
        )
        if deps.array_api_enabled:
            y: ArrayT = xp.zeros(
                out_shape,
                dtype=xp.result_type(ref, x),
                device=_array_device(x),
            )
        else:
            y = get_array_module(x).zeros(out_shape, dtype=self.dtype)
        if hasattr(self, "GT"):
            for isl in range(self.nsl):
                y = inplace_set(
                    xp.matmul(self.GT[isl, ...], x_s[isl, ...]), y, (isl, ...)
                )
        elif self.nz == 1:
            for isl in range(self.nsl):
                y = inplace_set(
                    xp.conj(xp.matmul(xp.conj(x_s[isl, ...]), self.G[isl, ...])),
                    y,
                    (isl, ...),
                )
        else:
            for isl in range(self.nsl):
                y = inplace_set(
                    xp.conj(xp.matmul(xp.conj(x_s[isl, ...].T), self.G[isl, ...]).T),
                    y,
                    (isl, ...),
                )
        res: ArrayT = xp.reshape(y, (-1,))
        return res

    @reshaped
    def _rmatvec(self, x: ArrayT) -> ArrayT:
        xp = array_namespace(x)
        if self.usematmul:
            return self._rmatvec_matmul(xp, x)
        return self._rmatvec_loop(xp, x)
