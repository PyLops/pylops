__all__ = ["Transpose"]

from typing import Any

import numpy as np

from pylops.orthogonaloperator import OrthogonalOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import (
    array_namespace,
    get_normalize_axis_index,
    xp_capabilities,
)
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayProtocol, DTypeLike, InputDimsLike


@xp_capabilities()
class Transpose(OrthogonalOperator):
    r"""Transpose operator.

    Transpose axes of a multi-dimensional array. This operator works with
    flattened input model (or data), which are however multi-dimensional in
    nature and will be reshaped and treated as such in both forward and adjoint
    modes.

    Parameters
    ----------
    dims : :obj:`tuple`, optional
        Number of samples for each dimension
    axes : :obj:`tuple`, optional
        Direction along which transposition is applied
    dtype : :obj:`str`, optional
        Type of elements in input array
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    axesd : :obj:`list`
        Axes to be used in adjoint mode.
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
        If ``axes`` contains repeated dimensions (or a dimension is missing)

    Notes
    -----
    The Transpose operator reshapes the input model into a multi-dimensional
    array of size ``dims`` and transposes (or swaps) its axes as defined
    in ``axes``.

    Similarly, in adjoint mode the data is reshaped into a multi-dimensional
    array whose size is a permuted version of ``dims`` defined by ``axes``.
    The array is then rearranged into the original model dimensions ``dims``.

    """

    def __init__(
        self,
        dims: InputDimsLike,
        axes: InputDimsLike,
        dtype: DTypeLike = "float64",
        name: str = "T",
    ) -> None:
        dims = _value_or_sized_to_tuple(dims)
        ndims = len(dims)
        self.axes = [get_normalize_axis_index()(ax, ndims) for ax in axes]

        # find out if all axes are present only once in axes
        if len(np.unique(self.axes)) != ndims:
            msg = (
                "axes must contain all dimensions, "
                f"and each dimension at least once, got {self.axes}, instead"
            )
            raise ValueError(msg)

        # find out how axes should be transposed in adjoint mode
        axesd = np.empty(ndims, dtype=int)
        axesd[self.axes] = np.arange(ndims, dtype=int)

        dimsd = np.empty(ndims, dtype=int)
        dimsd[axesd] = dims
        self.axesd = list(axesd)

        super().__init__(
            dtype=np.dtype(dtype),
            dims=dims,
            dimsd=tuple(int(d) for d in dimsd),
            name=name,
        )

    @reshaped
    def _matvec(self, x: ArrayProtocol) -> Any:
        return array_namespace(x).permute_dims(x, tuple(self.axes))

    @reshaped
    def _rmatvec(self, x: ArrayProtocol) -> Any:
        return array_namespace(x).permute_dims(x, tuple(self.axesd))
