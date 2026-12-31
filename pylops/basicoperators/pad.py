__all__ = ["Pad"]

from collections.abc import Sequence
from typing import Any

import numpy as np
from array_api_extra import pad as _xpx_pad

from pylops.orthogonaloperator import OrthogonalOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayProtocol, DTypeLike, InputDimsLike


@xp_capabilities()
class Pad(OrthogonalOperator):
    r"""Pad operator.

    Zero-pad model in forward model and extract non-zero subsequence
    in adjoint. Padding can be performed in one or multiple directions to any
    multi-dimensional input arrays.

    Parameters
    ----------
    dims : :obj:`int` or :obj:`tuple`
        Number of samples for each dimension
    pad : :obj:`tuple`
        Number of samples to pad. If ``dims`` is a scalar, ``pad`` is a single
        tuple ``(pad_in, pad_end)``. If ``dims`` is a tuple,
        ``pad`` is a tuple of tuples where each inner tuple contains
        the number of samples to pad in each dimension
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
    ortkind : :obj:`str` or :obj:`None`
        Orthogonality kind

    Raises
    ------
    ValueError
        If any element of ``pad`` is negative.

    Notes
    -----
    Given an array of size :math:`N`, the *Pad* operator simply adds
    :math:`\text{pad}_\text{in}` at the start and :math:`\text{pad}_\text{end}` at the end in forward mode:

    .. math::

        y_{i} = x_{i-\text{pad}_\text{in}}  \quad \forall
        i=\text{pad}_\text{in},\ldots,\text{pad}_\text{in}+N-1

    and :math:`y_i = 0 \quad \forall
    i=0,\ldots,\text{pad}_\text{in}-1, \text{pad}_\text{in}+N-1,\ldots,N+\text{pad}_\text{in}+\text{pad}_\text{end}`

    In adjoint mode, values from :math:`\text{pad}_\text{in}` to :math:`N-\text{pad}_\text{end}` are
    extracted from the data:

    .. math::

        x_{i} = y_{\text{pad}_\text{in}+i}  \quad \forall i=0, N-1

    """

    def __init__(
        self,
        dims: int | InputDimsLike,
        pad: tuple[int, int] | Sequence[tuple[int, int]],
        dtype: DTypeLike = "float64",
        name: str = "P",
    ) -> None:
        if np.any(np.array(pad) < 0):
            msg = "Padding must be positive or zero"
            raise ValueError(msg)
        dims = _value_or_sized_to_tuple(dims)
        # Accept (padbeg, padend) and [(padbeg, padend)]
        self.pad: Sequence[tuple[int, int]]
        if (
            len(dims) == 1
            and len(pad) == 2
            and isinstance(pad[0], (int, np.integer))
            and isinstance(pad[1], (int, np.integer))
        ):
            self.pad = [(int(pad[0]), int(pad[1]))]
        else:
            self.pad = [
                (int(p[0]), int(p[1]))
                for p in pad
                if not isinstance(p, (int, np.integer))
            ]
        dimsd = tuple(
            dim + before + after
            for dim, (before, after) in zip(dims, self.pad, strict=True)
        )
        super().__init__(dtype=np.dtype(dtype), dims=dims, dimsd=dimsd, name=name)
        # zero-padding is an isometry (orthogonal when no padding is applied)
        self.ortkind = "full" if self.shape[0] == self.shape[1] else "isometry"

    @reshaped
    def _matvec(self, x: Any) -> Any:
        return _xpx_pad(x, self.pad, mode="constant")

    @reshaped
    def _rmatvec(self, x: ArrayProtocol) -> Any:
        slices = tuple(
            slice(before, before + dim)
            for dim, (before, _) in zip(self.dims, self.pad, strict=True)
        )
        return x[slices]
