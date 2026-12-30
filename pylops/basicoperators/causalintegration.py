__all__ = ["CausalIntegration"]

from typing import Literal

import numpy as np
from array_api_extra import pad as _xpx_pad

from pylops import LinearOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import (
    array_namespace,
    inplace_add,
    inplace_set,
    xp_capabilities,
)
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayProtocol, DTypeLike, InputDimsLike


@xp_capabilities()
class CausalIntegration(LinearOperator):
    r"""Causal integration.

    Apply causal integration to a multi-dimensional array along ``axis``.

    Parameters
    ----------
    dims : :obj:`list` or :obj:`int`
        Number of samples for each dimension
    axis : :obj:`int`, optional
        .. versionadded:: 2.0.0

        Axis along which the model is integrated.
    sampling : :obj:`float`, optional
        Sampling step ``dx``.
    kind : :obj:`str`, optional
        Integration kind (``full``, ``half``, or ``trapezoidal``).
    removefirst : :obj:`bool`, optional
        Remove first sample (``True``) or not (``False``).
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
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.

    Notes
    -----
    The CausalIntegration operator applies a causal integration to any chosen
    direction of a multi-dimensional array.

    For simplicity, given a one dimensional array, the causal integration is:

    .. math::
        y(t) = \int\limits_{-\infty}^t x(\tau) \,\mathrm{d}\tau

    which can be discretised as :

    .. math::
        y[i] = \sum_{j=0}^i x[j] \,\Delta t

    or

    .. math::
        y[i] = \left(\sum_{j=0}^{i-1} x[j] + 0.5x[i]\right) \,\Delta t

    or

    .. math::
        y[i] = \left(\sum_{j=1}^{i-1} x[j] + 0.5x[0] + 0.5x[i]\right) \,\Delta t

    where :math:`\Delta t` is the ``sampling`` interval, and assuming the signal is zero
    before sample :math:`j=0`. In our implementation, the
    choice to add :math:`x[i]` or :math:`0.5x[i]` is made by selecting ``kind=full``
    or ``kind=half``, respectively. The choice to add :math:`0.5x[i]` and
    :math:`0.5x[0]` instead of made by selecting the ``kind=trapezoidal``.

    Note that the causal integral of a signal will depend, up to a constant,
    on causal start of the signal. For example if :math:`x(\tau) = t^2` the
    resulting indefinite integration is:

    .. math::
        y(t) = \int \tau^2 \,\mathrm{d}\tau = \frac{t^3}{3} + C

    However, if we apply a first derivative to :math:`y` always obtain:

    .. math::
        x(t) = \frac{\mathrm{d}y}{\mathrm{d}t} = t^2

    no matter the choice of :math:`C`.

    """

    def __init__(
        self,
        dims: int | InputDimsLike,
        axis: int = -1,
        sampling: float = 1.0,
        kind: Literal["full", "half", "trapezoidal"] = "full",
        removefirst: bool = False,
        dtype: DTypeLike = "float64",
        name: str = "C",
    ) -> None:
        self.axis = axis
        self.sampling = sampling
        # backwards compatible
        self.kind = kind
        self.removefirst = removefirst
        dims = _value_or_sized_to_tuple(dims)
        dimsd = list(dims)
        if self.removefirst:
            dimsd[self.axis] -= 1
        super().__init__(
            dtype=np.dtype(dtype), dims=dims, dimsd=tuple(dimsd), name=name
        )

    @reshaped(swapaxis=True)
    def _matvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        y = xp.multiply(self.sampling, xp.cumulative_sum(x, axis=-1))
        if self.kind in ("half", "trapezoidal"):
            y = xp.subtract(y, xp.divide(xp.multiply(self.sampling, x), 2.0))
        if self.kind == "trapezoidal":
            sl = (Ellipsis, slice(1, None))
            x0 = xp.take(x, xp.asarray([0], dtype=xp.int64), axis=-1)
            y = inplace_add(xp.divide(xp.multiply(-self.sampling, x0), 2.0), y, sl)
        if self.removefirst:
            y = xp.take(y, xp.arange(1, y.shape[-1]), axis=-1)
        return y

    @reshaped(swapaxis=True)
    def _rmatvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        if self.removefirst:
            pad_width = [(0, 0)] * (x.ndim - 1) + [(1, 0)]
            x = _xpx_pad(x, pad_width, mode="constant", xp=xp)
        xflip = xp.flip(x, axis=-1)
        if self.kind == "half":
            y = self.sampling * (xp.cumulative_sum(xflip, axis=-1) - xflip / 2.0)
        elif self.kind == "trapezoidal":
            y = self.sampling * (xp.cumulative_sum(xflip, axis=-1) - xflip / 2.0)
            y = inplace_set(
                self.sampling * xp.sum(xflip, axis=-1) / 2.0,
                y,
                (Ellipsis, -1),
            )
        else:
            y = self.sampling * xp.cumulative_sum(xflip, axis=-1)
        return xp.flip(y, axis=-1)
