__all__ = ["Shift"]

from typing import TYPE_CHECKING

import numpy as np

from pylops.basicoperators import Diagonal
from pylops.signalprocessing import FFT
from pylops.utils._internal import _value_or_sized_to_array
from pylops.utils.backend import get_normalize_axis_index, xp_capabilities
from pylops.utils.typing import DTypeLike, NDArray, Tfftengine_nfsm

if TYPE_CHECKING:
    from pylops.linearoperator import LinearOperator


@xp_capabilities(
    skip_backends=(
        ("array_api_strict", "constructs NumPy phase-shift diagonal"),
        ("torch", "constructs NumPy phase-shift diagonal"),
    ),
    reason=(
        "constructs phase-shift diagonal with NumPy; FFT backend supports Array API"
    ),
)
def Shift(
    dims: tuple,
    shift: float | NDArray,
    axis: int = -1,
    nfft: int = None,
    sampling: float = 1.0,
    real: bool = False,
    engine: Tfftengine_nfsm = "numpy",
    dtype: DTypeLike = "complex128",
    name: str = "S",
    **kwargs_fft,
) -> "LinearOperator":
    r"""Shift operator

    Apply fractional shift in the frequency domain along an ``axis``
    of a multi-dimensional array of size ``dims``.

    Parameters
    ----------
    dims : :obj:`tuple`
        Number of samples for each dimension
    shift : :obj:`float` or :obj:`numpy.ndarray`
        Fractional shift to apply in the same unit as ``sampling``. For multi-dimensional inputs,
        this can be a scalar to apply to every trace along the chosen axis or an array of shifts
        to be applied to each trace.
    axis : :obj:`int`, optional
        .. versionadded:: 2.0.0

        Axis along which shift is applied
    nfft : :obj:`int`, optional
        Number of samples in Fourier Transform (same as input if ``nfft=None``)
    sampling : :obj:`float`, optional
        Sampling step :math:`\Delta t`.
    real : :obj:`bool`, optional
        Model to which fft is applied has real numbers (``True``) or not
        (``False``). Used to enforce that the output of adjoint of a real
        model is real.
    engine : :obj:`str`, optional
        Engine used for fft computation (``numpy``, ``scipy``, or ``fftw``). Choose
        ``numpy`` when working with CuPy arrays.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)
    **kwargs_fft
        Arbitrary keyword arguments to be passed to the selected fft method

    Returns
    -------
    Op : :obj:`pylops.LinearOperator`
        Shift operator.

    Raises
    ------
    ValueError
        If ``dims`` is provided and ``axis`` is bigger than ``len(dims)``
    NotImplementedError
        If ``engine`` is neither ``numpy``, ``scipy``, nor ``fftw``

    Notes
    -----
    The Shift operator applies the forward Fourier transform, an element-wise
    complex scaling, and inverse fourier transform

    .. math::
         \mathbf{y}= \mathbf{F}^{-1} \mathbf{S} \mathbf{F} \mathbf{x}

    Here :math:`\mathbf{S}` is a diagonal operator that scales the Fourier
    transformed input by :math:`e^{-j2\pi f t_S}`, where :math:`t_S` is the
    chosen ``shift``.

    """
    Fop = FFT(
        dims,
        axis=axis,
        nfft=nfft,
        sampling=sampling,
        real=real,
        engine=engine,
        dtype=dtype,
        **kwargs_fft,
    )
    if isinstance(dims, int):
        dimsdiag = None
    else:
        dimsdiag = list(dims)
        dimsdiag[axis] = len(Fop.f)

    shift_arr = _value_or_sized_to_array(shift)

    if shift_arr.size == 1:
        shift_diag = np.exp(-1j * 2 * np.pi * Fop.f * shift_arr).astype(Fop.cdtype)
        Sop = Diagonal(shift_diag, dims=dimsdiag, axis=axis, dtype=Fop.cdtype)
    else:
        # add dimensions to shift to match dimensions of model and data
        axis = get_normalize_axis_index()(axis, len(dims))
        fdims = np.ones(shift_arr.ndim + 1, dtype=int)
        fdims[axis] = Fop.f.size
        f = Fop.f.reshape(fdims)
        sdims = np.ones(shift_arr.ndim + 1, dtype=int)
        sdims[:axis] = shift_arr.shape[:axis]
        sdims[axis + 1 :] = shift_arr.shape[axis:]
        shift_diag = np.exp(-1j * 2 * np.pi * f * shift_arr.reshape(sdims)).astype(
            Fop.cdtype
        )
        Sop = Diagonal(shift_diag, dtype=Fop.cdtype)
    Op = Fop.H * Sop * Fop
    Op.dims = Op.dimsd = Fop.dims
    # force dtype to that of input (FFT always upcasts it to complex)
    Op.dtype = dtype
    Op.name = name
    return Op
