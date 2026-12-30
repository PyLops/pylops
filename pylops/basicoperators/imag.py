__all__ = ["Imag"]


import numpy as np

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import array_namespace, xp_capabilities
from pylops.utils.typing import ArrayProtocol, DTypeLike, InputDimsLike


@xp_capabilities()
class Imag(LinearOperator):
    r"""Imag operator.

    Return the imaginary component of the input as a real value.
    The adjoint returns a complex number with zero real component and
    the imaginary component set to the real component of the input.

    Parameters
    ----------
    dims : :obj:`int` or :obj:`tuple`
        Number of samples for each dimension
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
    rdtype : :obj:`numpy.dtype`
        Real dtype corresponding to ``dtype``.
    shape : :obj:`tuple`
        Operator shape.

    Notes
    -----
    In forward mode:

    .. math::

        y_{i} = \Im\{x_{i}\} \quad \forall i=0,\ldots,N-1

    In adjoint mode:

    .. math::

        x_{i} = 0 + i\Re\{y_{i}\} \quad \forall i=0,\ldots,N-1

    """

    def __init__(
        self,
        dims: int | InputDimsLike,
        dtype: DTypeLike = "complex128",
        name: str = "I",
    ) -> None:
        dims = _value_or_sized_to_tuple(dims)
        super().__init__(
            dtype=np.dtype(dtype), dims=dims, dimsd=dims, clinear=False, name=name
        )
        self.rdtype = np.real(np.ones(1, self.dtype)).dtype

    def _matvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        im = xp.imag(x) if xp.isdtype(x.dtype, "complex floating") else xp.zeros_like(x)
        res: ArrayProtocol = im if deps.array_api_enabled else im.astype(self.rdtype)
        return res

    def _rmatvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        c = 1j * xp.real(x)
        res: ArrayProtocol = c if deps.array_api_enabled else c.astype(self.dtype)
        return res
