__all__ = ["Demosaicing"]

import numpy as np

from pylops import LinearOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import to_cupy_conditional, xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import DTypeLike, InputDimsLike, NDArray

# colour index of the 2x2 Bayer tile (row-major) for each supported pattern
_PATTERNS = {
    "RGGB": (0, 1, 1, 2),
    "BGGR": (2, 1, 1, 0),
    "GRBG": (1, 0, 2, 1),
    "GBRG": (1, 2, 0, 1),
}


@xp_capabilities(
    skip_backends=(
        ("array_api_strict", "constructs NumPy Bayer mask"),
        ("torch", "constructs NumPy Bayer mask"),
    ),
    reason="constructs Bayer mask with NumPy",
)
class Demosaicing(LinearOperator):
    r"""Demosaicing operator.

    Model the acquisition of a colour image with a camera sensor equipped with a
    Bayer colour filter array (CFA): every pixel of the sensor records a single
    colour (red, green or blue) and the RGB image is therefore sampled into a
    single-channel mosaic. The inverse problem of recovering the RGB image from
    the mosaic is known as demosaicing.

    Parameters
    ----------
    dims : :obj:`list` or :obj:`tuple`
        Number of samples of the spatial dimensions of the image, ``(ny, nx)``.
        The model is an array of size ``(3, ny, nx)`` (colour channels in the
        order R, G, B) and the data is an array of size ``(ny, nx)``.
    pattern : :obj:`str`, optional
        Bayer pattern (``RGGB``, ``BGGR``, ``GRBG`` or ``GBRG``), given by the
        colours of the top-left :math:`2 \times 2` tile of the sensor in row-major
        order.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    mask : :obj:`numpy.ndarray`
        Boolean array of size ``(3, ny, nx)`` that is ``True`` where each colour
        is sampled by the CFA.
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.
    explicit : :obj:`bool`
        Operator contains a matrix that can be solved explicitly (``True``) or
        not (``False``).

    Raises
    ------
    ValueError
        If ``dims`` does not contain 2 elements or ``pattern`` is not one of the
        supported patterns.

    See Also
    --------
    pylops.Restriction : Restriction (or sampling) operator

    Notes
    -----
    The Demosaicing operator keeps, for every pixel :math:`(i, j)`, the colour
    :math:`c(i, j)` sampled by the CFA:

    .. math::
        y[i, j] = \sum_{c=0}^{2} m_c[i, j] \, x[c, i, j]

    where :math:`m_c[i, j]=1` if :math:`c=c(i, j)` and zero otherwise. For an
    ``RGGB`` pattern, red is sampled at (even, even) pixels, blue at (odd, odd)
    pixels and green at the remaining ones. Since each pixel is associated to
    one colour only, the operator is a restriction of the flattened RGB image
    and its adjoint places the mosaic values back in the corresponding colour
    channel, leaving zeros elsewhere:

    .. math::
        x[c, i, j] = m_c[i, j] \, y[i, j]

    """

    def __init__(
        self,
        dims: InputDimsLike,
        pattern: str = "RGGB",
        dtype: DTypeLike = "float64",
        name: str = "D",
    ) -> None:
        dims = _value_or_sized_to_tuple(dims)
        if len(dims) != 2:
            msg = "dims must contain 2 elements"
            raise ValueError(msg)
        if pattern not in _PATTERNS:
            msg = f"pattern must be one of {tuple(_PATTERNS)}, got {pattern}"
            raise ValueError(msg)
        self.pattern = pattern

        super().__init__(
            dtype=np.dtype(dtype),
            dims=(3, *dims),
            dimsd=dims,
            name=name,
        )

        # Bayer mask: mask[c, i, j] is True if colour c is sampled at pixel (i, j)
        self.mask = np.zeros(self.dims, dtype=bool)
        for k, c in enumerate(_PATTERNS[pattern]):
            self.mask[c, k // 2 :: 2, k % 2 :: 2] = True

    @reshaped
    def _matvec(self, x: NDArray) -> NDArray:
        self.mask = to_cupy_conditional(x, self.mask)
        return (x * self.mask).sum(axis=0)

    @reshaped
    def _rmatvec(self, x: NDArray) -> NDArray:
        self.mask = to_cupy_conditional(x, self.mask)
        return x[None] * self.mask
