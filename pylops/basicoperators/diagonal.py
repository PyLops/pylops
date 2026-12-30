__all__ = ["Diagonal"]


import math
from typing import Any

import numpy as np
from array_api_extra import create_diagonal

from pylops import LinearOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import array_namespace, to_cupy_conditional, xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import (
    ArrayProtocol,
    ArrayT,
    DTypeLike,
    InputDimsLike,
    Tfftengine_ncj,
)


@xp_capabilities()
class Diagonal(LinearOperator):
    r"""Diagonal operator.

    Applies element-wise multiplication of the input vector with the vector
    ``diag`` in forward and with its complex conjugate in adjoint mode.

    This operator can also broadcast; in this case the input vector is
    reshaped into its dimensions ``dims`` and the element-wise multiplication
    with ``diag`` is performed along ``axis``. Note that the
    vector ``diag`` will need to have size equal to ``dims[axis]``.

    Parameters
    ----------
    diag : :obj:`numpy.ndarray`
        Array to be used for element-wise multiplication. When ``dims=None``,
        it can be N-dimensional and the dimensions of the operator are
        inferred from its shape; otherwise, it must be a vector of size
        ``dims[axis]``. Must contain more than one element (to scale an
        operator by a scalar, use ``scalar * Op``).
    dims : :obj:`list`, optional
        Number of samples for each dimension
        (``None`` to infer them from ``diag.shape``)
    axis : :obj:`int`, optional
        .. versionadded:: 2.0.0

        Axis along which multiplication is applied.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening. In
        this case, same as ``dims``.
    complex : :obj:`bool`
        Vector to be used for element-wise multiplication has complex numbers
        (``True``) or not (``False``).
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    ValueError
        If ``diag`` contains a single element.

    Notes
    -----
    Element-wise multiplication between the model :math:`\mathbf{x}` and/or
    data :math:`\mathbf{y}` vectors and the array :math:`\mathbf{d}`
    can be expressed as

    .. math::

        y_i = d_i x_i  \quad \forall i=1,2,\ldots,N

    This is equivalent to a matrix-vector multiplication with a matrix
    containing the vector :math:`\mathbf{d}` along its main diagonal.

    For real-valued ``diag``, the Diagonal operator is self-adjoint as the
    adjoint of a diagonal matrix is the diagonal matrix itself. For
    complex-valued ``diag``, the adjoint is equivalent to the element-wise
    multiplication with the complex conjugate elements of ``diag``.

    """

    def __init__(
        self,
        diag: ArrayProtocol,
        dims: int | InputDimsLike | None = None,
        axis: int = -1,
        dtype: DTypeLike = "float64",
        name: str = "D",
    ) -> None:
        if math.prod(d for d in diag.shape if d is not None) == 1:
            msg = (
                "diag must have more than one element; to scale an operator "
                "by a scalar use scalar * Op (e.g., scalar * Identity(N))"
            )
            raise ValueError(msg)
        self.diag = diag
        self.axis = axis
        origdims = dims
        dims_t = (
            tuple(int(d) for d in self.diag.shape if d is not None)
            if dims is None
            else _value_or_sized_to_tuple(dims)
        )
        super().__init__(dtype=np.dtype(dtype), dims=dims_t, dimsd=dims_t, name=name)

        xp = array_namespace(self.diag)
        self.complex = bool(xp.isdtype(self.diag.dtype, "complex floating"))
        if origdims is not None:
            diagdims = [1] * len(self.dims)
            diagdims[axis] = self.dims[axis]
            self.diag = xp.reshape(self.diag, tuple(diagdims))

    @reshaped
    def _matvec(self, x: ArrayT) -> ArrayT:
        if type(self.diag) is not type(x):
            self.diag = to_cupy_conditional(x, self.diag)
        res: ArrayT = array_namespace(self.diag, x).multiply(self.diag, x)
        return res

    @reshaped
    def _rmatvec(self, x: ArrayT) -> ArrayT:
        if type(self.diag) is not type(x):
            self.diag = to_cupy_conditional(x, self.diag)
        xp = array_namespace(self.diag, x)
        diagadj = xp.conj(self.diag) if self.complex else self.diag
        res: ArrayT = xp.multiply(diagadj, x)
        return res

    def matrix(self) -> ArrayProtocol:
        """Return diagonal matrix as dense :obj:`numpy.ndarray`

        Returns
        -------
        densemat : :obj:`numpy.ndarray`
            Dense matrix.

        """
        xp = array_namespace(self.diag)
        diag_flat: Any = xp.reshape(self.diag, (-1,))
        return create_diagonal(diag_flat)

    def todense(self, backend: Tfftengine_ncj = "numpy") -> Any:
        """Fast implementation of todense based on known structure of the
        operator

        Returns
        -------
        densemat : :obj:`numpy.ndarray`
            Dense matrix.
        """
        if self.diag.ndim == 1 or self.diag.shape == self.dims:
            return self.matrix()
        else:
            dims = list(self.dims)
            dims[self.axis] = 1
            xp = array_namespace(self.diag)
            diag_flat: Any = xp.reshape(xp.tile(self.diag, tuple(dims)), (-1,))
            return create_diagonal(diag_flat)

    def lipschitz(
        self,
        square: bool = False,
        power_iter: bool = False,
        backend: str = "numpy",
        **kwargs_eig: dict[str, Any],
    ) -> float:
        r"""Lipschitz constant.

        Return the Lipschitz constant, which for a Diagonal operator is
        simply the maximum absolute value of the elements in ``diag``.

        Parameters
        ----------
        square : :obj:`bool`, optional
            Return the square of the Lipschitz constant
            :math:`\lambda_{max}(\mathbf{A}^H\mathbf{A})` (``True``) instead of
            the Lipschitz constant itself (``False``). The squared value can be
            used directly where solvers need :math:`\lambda_{max}`.
        power_iter : :obj:`bool`, optional
            Not used, kept for compatibility with
            :meth:`pylops.LinearOperator.lipschitz`.
        backend : :obj:`str`, optional
            Not used, kept for compatibility with
            :meth:`pylops.LinearOperator.lipschitz`.
        **kwargs_eig
            Not used, kept for compatibility with
            :meth:`pylops.LinearOperator.lipschitz`.

        Returns
        -------
        lip : :obj:`float`
            Lipschitz constant (or its square if ``square=True``).

        """
        xp = array_namespace(self.diag)
        maxeig = float(xp.max(xp.abs(self.diag)))
        return maxeig**2 if square else maxeig
