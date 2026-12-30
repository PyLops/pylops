__all__ = ["Symmetrize"]


from typing import Any

import numpy as np

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import (
    array_swapaxes,
    get_array_module,
    inplace_add,
    inplace_set,
    xp_capabilities,
)
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayProtocol, DTypeLike, InputDimsLike


@xp_capabilities()
class Symmetrize(LinearOperator):
    r"""Symmetrize along an axis.

    Symmetrize a multi-dimensional array along ``axis``.

    Parameters
    ----------
    dims : :obj:`list` or :obj:`int`
        Number of samples for each dimension
        (``None`` if only one dimension is available)
    axis : :obj:`int`, optional
        .. versionadded:: 2.0.0

        Axis along which model is symmetrized.
    dtype : :obj:`str`, optional
        Type of elements in input array
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    nsym : :obj:`int`
        Number of samples along the symmetrized axis.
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
    The Symmetrize operator constructs a symmetric array given an input model
    in forward mode, by pre-pending the input model in reversed order.

    For simplicity, given a one dimensional array, the forward operation can
    be expressed as:

    .. math::
        y[i] = \begin{cases}
        x[i-N+1],& i\geq N\\
        x[N-1-i],& \text{otherwise}
        \end{cases}

    for :math:`i=0,1,2,\ldots,2N-2`, where :math:`N` is the dimension of the input
    model.

    In adjoint mode, the Symmetrize operator assigns the sums of the elements
    in position :math:`N-1-i` and :math:`N-1+i` to position :math:`i` as follows:

    .. math::
        \begin{multline}
        x[i] = y[N-1-i]+y[N-1+i] \quad \forall i=0,2,\ldots,N-1
        \end{multline}

    apart from the central sample where :math:`x[0] = y[N-1]`.
    """

    def __init__(
        self,
        dims: int | InputDimsLike,
        axis: int = -1,
        dtype: DTypeLike = "float64",
        name: str = "S",
    ) -> None:
        dims = _value_or_sized_to_tuple(dims)
        self.axis = axis
        self.nsym = dims[self.axis]
        dimsd = list(dims)
        dimsd[self.axis] = 2 * dims[self.axis] - 1
        self._slice1 = tuple([slice(None, None)] * (len(dims) - 1) + [slice(1, None)])
        self._slicensym_1 = tuple(
            [slice(None, None)] * (len(dims) - 1) + [slice(self.nsym - 1, None)]
        )
        self._slice_nsym_1 = tuple(
            [slice(None, None)] * (len(dims) - 1) + [slice(None, self.nsym - 1)]
        )

        super().__init__(
            dtype=np.dtype(dtype), dims=dims, dimsd=tuple(dimsd), name=name
        )

    @reshaped(swapaxis=True)
    def _matvec(self, x: ArrayProtocol) -> Any:
        ncp = get_array_module(x)
        dtype = x.dtype if deps.array_api_enabled else self.dtype
        y = ncp.zeros(self.dimsd, dtype=dtype)
        y = array_swapaxes(y, self.axis, -1)
        y = inplace_set(x, y, self._slicensym_1)
        y = inplace_set(ncp.flip(x, axis=-1)[..., :-1], y, self._slice_nsym_1)
        return y

    @reshaped(swapaxis=True)
    def _rmatvec(self, x: ArrayProtocol) -> Any:
        ncp = get_array_module(x)
        y = ncp.asarray(x[..., self.nsym - 1 :], copy=True)  # type: ignore[index]
        y = inplace_add(
            ncp.flip(x[..., : self.nsym - 1], axis=-1),  # type: ignore[index]
            y,
            self._slice1,
        )
        return y
