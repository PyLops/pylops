__all__ = [
    "mae",
    "mse",
    "snr",
    "psnr",
]


import numpy as np

from pylops.utils.typing import ArrayLike


def _promote_small_integer(x: ArrayLike) -> ArrayLike:
    """Prevent wraparound without rounding adjacent 64-bit samples to the same value."""
    if hasattr(x, "dtype") and x.dtype.kind in "iu" and x.dtype.itemsize <= 4:
        return x.astype(np.float64)
    return x


def mae(xref: ArrayLike, xcmp: ArrayLike) -> float:
    """Mean Absolute Error (MAE)

    Compute Mean Absolute Error between two vectors

    Parameters
    ----------
    xref : :obj:`numpy.ndarray`
        Reference vector
    xcmp : :obj:`numpy.ndarray`
        Comparison vector

    Returns
    -------
    mae : :obj:`float`
        Mean Absolute Error

    """
    mae = np.mean(np.abs(_promote_small_integer(xref) - _promote_small_integer(xcmp)))
    return mae


def mse(xref: ArrayLike, xcmp: ArrayLike) -> float:
    """Mean Square Error (MSE)

    Compute Mean Square Error between two vectors

    Parameters
    ----------
    xref : :obj:`numpy.ndarray`
        Reference vector
    xcmp : :obj:`numpy.ndarray`
        Comparison vector

    Returns
    -------
    mse : :obj:`float`
        Mean Square Error

    """
    mse = np.mean(
        np.abs(_promote_small_integer(xref) - _promote_small_integer(xcmp)) ** 2
    )
    return mse


def snr(xref: ArrayLike, xcmp: ArrayLike) -> float:
    """Signal to Noise Ratio (SNR)

    Compute Signal to Noise Ratio between two vectors

    Parameters
    ----------
    xref : :obj:`numpy.ndarray`
        Reference vector
    xcmp : :obj:`numpy.ndarray`
        Comparison vector

    Returns
    -------
    snr : :obj:`float`
        Signal to Noise Ratio of ``xcmp`` with respect to ``xref``

    """
    xref = _promote_small_integer(xref)
    xrefv = np.mean(np.abs(xref) ** 2)
    snr = 10.0 * np.log10(xrefv / mse(xref, xcmp))
    return snr


def psnr(
    xref: ArrayLike,
    xcmp: ArrayLike,
    xmax: float | None = None,
    xmin: float | None = 0.0,
) -> float:
    """Peak Signal to Noise Ratio (PSNR)

    Compute Peak Signal to Noise Ratio between two vectors

    Parameters
    ----------
    xref : :obj:`numpy.ndarray`
        Reference vector
    xcmp : :obj:`numpy.ndarray`
        Comparison vector
    xmax : :obj:`float`, optional
      Maximum value to use. If ``None``, the actual maximum of
      the reference vector is used
    xmin : :obj:`float`, optional
      Minimum value to use. If ``None``, the actual minimum of
      the reference vector is used (``0`` is default for
      backward compatibility)

    Returns
    -------
    psnr : :obj:`float`
      Peak Signal to Noise Ratio of ``xcmp`` with respect to ``xref``

    """
    if xmax is None:
        xmax = xref.max()
    if xmin is None:
        xmin = xref.min()
    xrange = _promote_small_integer(xmax) - _promote_small_integer(xmin)
    psnr = 10.0 * np.log10(xrange**2 / mse(xref, xcmp))
    return psnr
