__all__ = ["DCT"]

from typing import Literal

import numpy as np
from scipy import fft

from pylops.orthogonaloperator import OrthogonalOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import array_namespace, xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import ArrayT, DTypeLike, InputDimsLike


@xp_capabilities(reason="Array API supported with SciPy >= 1.13 and SCIPY_ARRAY_API=1")
class DCT(OrthogonalOperator):
    r"""Discrete Cosine Transform.

    Apply 1D or ND-Cosine Transform along one or more ``axes`` of a multi-dimensional
    array of size ``dims``.

    Note that the DCT operator is an overload of :py:func:`scipy.fft.dctn` in
    forward mode and :py:func:`scipy.fft.idctn` in adjoint mode.

    Parameters
    ----------
    dims : :obj:`int` or :obj:`tuple`
        Number of samples for each dimension
    type : :obj:`int`, optional
        Type of DCT (see scipy's documentation for more details). Default type is 2.
    axes : :obj:`int` or :obj:`list`, optional
        Axes over which the DCT is computed. If ``None``, the transform is applied
        over all axes.
    workers : :obj:`int`, optional
        Maximum number of workers to use for parallel computation. If negative,
        the value wraps around from os.cpu_count().
    dtype : :obj:`DTypeLike`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening. In
        this case, same as ``dims``.
    shape : :obj:`tuple`
        Operator shape.
    ortkind : :obj:`str` or :obj:`None`
        Orthogonality kind

    Raises
    ------
    ValueError
        If ``type`` is different from 1, 2, 3, or 4.

    Notes
    -----
    The DCT operator applies the Discrete Cosine Transform in forward mode and the Inverse Discrete Cosine Transform
    in adjoint mode. This transform expresses a signal as a sum of cosine functions oscillating at different
    frequencies. By doing so, no information is lost and the energy is compacted into the top left corner of the
    transform. When applied to multi-dimensional arrays, the DCT operator is simply a cascade of one-dimensional DCT
    operators acting along the different axes,

    Finally, note that the DCT operator is implemented with normalization mode ``norm="ortho"`` to ensure symmetric
    scaling.

    """

    def __init__(
        self,
        dims: int | InputDimsLike,
        type: Literal[1, 2, 3, 4] = 2,
        axes: InputDimsLike | None = None,
        dtype: DTypeLike = "float64",
        workers: int | None = None,
        name: str = "C",
    ) -> None:
        if type > 4 or type < 1:
            msg = f"Wrong `type`, it can only be 1, 2, 3 or 4, got {type}"
            raise ValueError(msg)
        self.type = type
        self.axes = axes
        self.workers = workers
        self.dims = _value_or_sized_to_tuple(dims)
        super().__init__(
            dtype=np.dtype(dtype), dims=self.dims, dimsd=self.dims, name=name
        )

    @reshaped
    def _matvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = array_namespace(x).asarray(
            fft.dctn(
                x, axes=self.axes, type=self.type, norm="ortho", workers=self.workers
            )
        )
        return res

    @reshaped
    def _rmatvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = array_namespace(x).asarray(
            fft.idctn(
                x, axes=self.axes, type=self.type, norm="ortho", workers=self.workers
            )
        )
        return res
