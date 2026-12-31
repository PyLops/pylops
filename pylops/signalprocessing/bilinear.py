__all__ = ["Bilinear"]

import logging

import numpy as np

from pylops import LinearOperator
from pylops.signalprocessing._interp_utils import _ensure_iava_is_unique
from pylops.utils.backend import (
    get_add_at,
    get_array_module,
    to_numpy,
    xp_capabilities,
)
from pylops.utils.decorators import reshaped
from pylops.utils.typing import DTypeLike, InputDimsLike, NDArray, SamplingLike

logger = logging.getLogger(__name__)


@xp_capabilities(
    skip_backends=(
        ("array_api_strict", "uses fancy-index scatter accumulation in _rmatvec"),
    ),
    reason="uses get_add_at in _rmatvec",
)
class Bilinear(LinearOperator):
    r"""Bilinear interpolation operator.

    Apply bilinear interpolation onto fractional positions ``iava``
    along the first two axes of a n-dimensional array.

    .. note:: The vector ``iava`` should contain unique pairs. If the same
       pair is repeated twice an error will be raised.

    Parameters
    ----------
    iava : :obj:`list` or :obj:`numpy.ndarray`
         Array of size :math:`[2 \times n_\text{ava}]` containing
         pairs of floating indices of locations of available samples
         for interpolation.
    dims : :obj:`list`
        Number of samples for each dimension
    forceflat : :obj:`bool`, optional
        .. versionadded:: 2.2.0

        Force an array to be flattened after rmatvec. Note that this is only
        required when `len(dims)=2`, otherwise pylops will detect whether to
        return a 1d or nd array.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    iava_t : :obj:`numpy.ndarray`
        Indices of points above `iava` for bilinear interpolation.
    iava_b : :obj:`numpy.ndarray`
        Indices of points below `iava` for bilinear interpolation.
    iava_l : :obj:`numpy.ndarray`
        Indices of points left of `iava` for bilinear interpolation.
    iava_r : :obj:`numpy.ndarray`
        Indices of points right of `iava` for bilinear interpolation.
    weights_tb : :obj:`numpy.ndarray`
        Weights for top/bottom points for bilinear interpolation.
    weights_lr : :obj:`numpy.ndarray`
        Weights for left/right points for bilinear interpolation.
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
        If the vector ``iava`` contains repeated values.

    Notes
    -----
    Bilinear interpolation of a subset of :math:`N` values at locations
    ``iava`` from an input n-dimensional vector :math:`\mathbf{x}` of size
    :math:`[m_1 \times m_2 \times ... \times m_{ndim}]` can be expressed as:

    .. math::

        y_{\mathbf{i}} = (1-w^0_{i}) (1-w^1_{i}) x_{l^{l,0}_i, l^{l,1}_i} +
            w^0_{i} (1-w^1_{i}) x_{l^{r,0}_i, l^{l,1}_i} +
            (1-w^0_{i}) w^1_{i} x_{l^{l,0}_i, l^{r,1}_i} +
            w^0_{i} w^1_{i} x_{l^{r,0}_i, l^{r,1}_i}
        \quad \forall i=1,2,\ldots,M

    where :math:`\mathbf{l^{l,0}}=[\lfloor l_1^0 \rfloor,
    \lfloor l_2^0 \rfloor, ..., \lfloor l_N^0 \rfloor]`,
    :math:`\mathbf{l^{l,1}}=[\lfloor l_1^1 \rfloor,
    \lfloor l_2^1 \rfloor, ..., \lfloor l_N^1 \rfloor]`,
    :math:`\mathbf{l^{r,0}}=[\lfloor l_1^0 \rfloor + 1,
    \lfloor l_2^0 \rfloor + 1, ..., \lfloor l_N^0 \rfloor + 1]`,
    :math:`\mathbf{l^{r,1}}=[\lfloor l_1^1 \rfloor + 1,
    \lfloor l_2^1 \rfloor + 1, ..., \lfloor l_N^1 \rfloor + 1]`,
    are vectors containing the indices of the original array at which samples
    are taken, and :math:`\mathbf{w^j}=[l_1^i - \lfloor l_1^i \rfloor,
    l_2^i - \lfloor l_2^i \rfloor, ..., l_N^i - \lfloor l_N^i \rfloor]`
    (:math:`\forall j=0,1`) are the bilinear interpolation weights.

    """

    def __init__(
        self,
        iava: SamplingLike,
        dims: InputDimsLike,
        forceflat: bool | None = None,
        dtype: DTypeLike = "float64",
        name: str = "B",
    ) -> None:
        # define dimension of data
        ndims = len(dims)
        dimsd = [len(iava[1])] + list(dims[2:])
        # check if forceflat is needed and set it back to None otherwise
        if ndims > 2:
            if forceflat is not None:
                logger.warning(
                    f"Setting forceflat=None since len(dims)={len(dims)}>2. "
                    f"PyLops will automatically detect whether to return "
                    f"a 1d or nd array based on the shape of the input"
                    f"array."
                )
                forceflat = None
        super().__init__(
            dtype=np.dtype(dtype),
            dims=dims,
            dimsd=dimsd,
            forceflat=forceflat,
            name=name,
        )

        ncp = get_array_module(iava)

        # check non-unique pairs (works only with numpy arrays)
        _ensure_iava_is_unique(
            iava=to_numpy(iava),
            axis=1,
        )

        # find indices and weights
        self.iava_t = ncp.floor(iava[0]).astype(int)
        self.iava_b = self.iava_t + 1
        self.weights_tb = (iava[0] - self.iava_t).astype(self.dtype)
        self.iava_l = ncp.floor(iava[1]).astype(int)
        self.iava_r = self.iava_l + 1
        self.weights_lr = (iava[1] - self.iava_l).astype(self.dtype)

        # expand dims to weights for nd-arrays
        if ndims > 2:
            for _ in range(ndims - 2):
                self.weights_tb = ncp.expand_dims(self.weights_tb, axis=-1)
                self.weights_lr = ncp.expand_dims(self.weights_lr, axis=-1)

    @reshaped
    def _matvec(self, x: NDArray) -> NDArray:
        return (
            x[self.iava_t, self.iava_l] * (1 - self.weights_tb) * (1 - self.weights_lr)
            + x[self.iava_t, self.iava_r] * (1 - self.weights_tb) * self.weights_lr
            + x[self.iava_b, self.iava_l] * self.weights_tb * (1 - self.weights_lr)
            + x[self.iava_b, self.iava_r] * self.weights_tb * self.weights_lr
        )

    @reshaped
    def _rmatvec(self, x: NDArray) -> NDArray:
        ncp = get_array_module(x)
        ncp_add_at = get_add_at(x)
        y = ncp.zeros(self.dims, dtype=self.dtype)
        ncp_add_at(
            y,
            tuple([self.iava_t, self.iava_l]),
            x * (1 - self.weights_tb) * (1 - self.weights_lr),
        )
        ncp_add_at(
            y,
            tuple([self.iava_t, self.iava_r]),
            x * (1 - self.weights_tb) * self.weights_lr,
        )
        ncp_add_at(
            y,
            tuple([self.iava_b, self.iava_l]),
            x * self.weights_tb * (1 - self.weights_lr),
        )
        ncp_add_at(
            y, tuple([self.iava_b, self.iava_r]), x * self.weights_tb * self.weights_lr
        )
        return y
