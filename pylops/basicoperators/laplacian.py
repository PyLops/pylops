__all__ = ["Laplacian"]

from typing import Any

import numpy as np

from pylops import LinearOperator
from pylops.basicoperators import SecondDerivative
from pylops.utils import deps
from pylops.utils.backend import get_normalize_axis_index, xp_capabilities
from pylops.utils.typing import (
    ArrayProtocol,
    DTypeLike,
    InputDimsLike,
    SamplingLike,
    Tderivkind,
)


@xp_capabilities()
class Laplacian(LinearOperator):
    r"""Laplacian.

    Apply second-order centered Laplacian operator to a multi-dimensional array.

    .. note:: At least 2 dimensions are required, use
      :py:func:`pylops.SecondDerivative` for 1d arrays.

    Parameters
    ----------
    dims : :obj:`tuple`
        Number of samples for each dimension.
    axes : :obj:`tuple`, optional
        .. versionadded:: 2.0.0

        Axes along which the Laplacian is applied.
    weights : :obj:`tuple`, optional
        Weight to apply to each direction (real laplacian operator if
        ``weights=(1, 1)``)
    sampling : :obj:`tuple`, optional
        Sampling steps for each direction
    edge : :obj:`bool`, optional
        Use reduced order derivative at edges (``True``) or
        ignore them (``False``) for centered derivative
    kind : :obj:`str`, optional
        Derivative kind (``forward``, ``centered``, or ``backward``)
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

    Raises
    ------
    ValueError
        If ``axes``, ``weights``, and ``sampling`` do not have the same size

    Notes
    -----
    The Laplacian operator applies a second derivative along two directions of
    a multi-dimensional array.

    For simplicity, given a two dimensional array, the Laplacian is:

    .. math::
        y[i, j] = (x[i+1, j] + x[i-1, j] + x[i, j-1] +x[i, j+1] - 4x[i, j])
                  / (\Delta x \Delta y)

    """

    def __init__(
        self,
        dims: InputDimsLike,
        axes: InputDimsLike = (-2, -1),
        weights: SamplingLike = (1.0, 1.0),
        sampling: SamplingLike = (1.0, 1.0),
        edge: bool = False,
        kind: Tderivkind = "centered",
        dtype: DTypeLike = "float64",
        name: str = "L",
    ):
        axes = tuple(get_normalize_axis_index()(ax, len(dims)) for ax in axes)
        if not (len(axes) == len(weights) == len(sampling)):
            msg = "axes, weights, and sampling have different size"
            raise ValueError(msg)
        self.axes = axes
        self.weights = weights
        self.sampling = sampling
        self.edge = edge
        self.kind = kind
        Op = self._calc_l2op(
            dims=dims,
            axes=axes,
            sampling=sampling,
            edge=edge,
            kind=kind,
            dtype=dtype,
            weights=weights,
        )
        super().__init__(Op=Op, name=name)

    def _matvec(self, x: ArrayProtocol) -> Any:
        return super()._matvec(x)

    def _rmatvec(self, x: ArrayProtocol) -> Any:
        return super()._rmatvec(x)

    @staticmethod
    def _calc_l2op(
        dims: InputDimsLike,
        axes: InputDimsLike,
        weights: SamplingLike,
        sampling: SamplingLike,
        edge: bool,
        kind: Tderivkind,
        dtype: DTypeLike,
    ) -> LinearOperator:
        w_vals: Any = (
            [float(w) for w in weights]
            if deps.array_api_enabled
            else np.array(weights, dtype=dtype)
        )
        s_vals: Any = (
            [float(s) for s in sampling]
            if deps.array_api_enabled
            else np.array(sampling, dtype=dtype)
        )
        l2op: LinearOperator = SecondDerivative(
            dims, axis=axes[0], sampling=s_vals[0], edge=edge, kind=kind, dtype=dtype
        )
        dims = l2op.dims
        if w_vals[0] != 1.0:
            l2op *= w_vals[0]
        for ax, samp, weight in zip(axes[1:], s_vals[1:], w_vals[1:], strict=True):
            tmpop = SecondDerivative(
                dims, axis=ax, sampling=samp, edge=edge, kind=kind, dtype=dtype
            )
            if weight != 1.0:
                tmpop *= weight
            l2op += tmpop
        return l2op
