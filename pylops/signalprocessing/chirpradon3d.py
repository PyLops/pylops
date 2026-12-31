__all__ = ["ChirpRadon3D"]

from typing import Literal

import numpy as np

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils.backend import xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import DTypeLike, NDArray

from ._chirpradon3d import _chirp_radon_3d

pyfftw_message = deps.pyfftw_import("the chirpradon3d module")

if pyfftw_message is None:
    from ._chirpradon3d import _chirp_radon_3d_fftw


@xp_capabilities(
    np_only=True,
    reason="uses NumPy/pyFFTW FFT/chirp kernels",
)
class ChirpRadon3D(LinearOperator):
    r"""3D Chirp Radon transform

    Apply Radon forward (and adjoint) transform using Fast Fourier Transform
    and Chirp functions to a 3-dimensional array of size
    :math:`[n_y \times n_x \times n_t]` (both in forward and adjoint mode).

    Note that forward and adjoint are swapped compared to the time-space
    implementation in :class:`pylops.signalprocessing.Radon3D` and a direct
    `inverse` method is also available for this implementation.

    Parameters
    ----------
    taxis : :obj:`numpy.ndarray`
        Time axis
    hxaxis : :obj:`numpy.ndarray`
        Fast spatial axis
    hyaxis : :obj:`numpy.ndarray`
        Slow spatial axis
    pmax : :obj:`numpy.ndarray`
        Two element array :math:`(p_{y,\text{max}}, p_{x,\text{max}})` of :math:`\tan`
        of maximum stacking angles in :math:`y` and :math:`x` directions
        :math:`(\tan(\alpha_{y,\text{max}}), \tan(\alpha_{x,\text{max}}))`. If one operates
        in terms of minimum velocity :math:`c_0`, then
        :math:`p_{y,\text{max}}=c_0\,\mathrm{d}y/\mathrm{d}t` and :math:`p_{x,\text{max}}=c_0\,\mathrm{d}x/\mathrm{d}t`
    engine : :obj:`str`, optional
        Engine used for fft computation (``numpy`` or ``fftw``)
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)
    **kwargs_fftw
        Arbitrary keyword arguments for :py:class:`pyfftw.FFTW`
        (recommended: ``flags=('FFTW_ESTIMATE', ), threads=NTHREADS``)

    Attributes
    ----------
    ny : :obj:`int`
        Number of samples in the first spatial axis.
    nx : :obj:`int`
        Number of samples in the second spatial axis.
    nt : :obj:`int`
        Number of samples in time axis.
    dy : :obj:`int`
        Sampling step in the first spatial axis.
    dx : :obj:`int`
        Sampling step in the second spatial axis.
    dt : :obj:`float`
        Sampling step in time axis.
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening. In
        this case, same as ``dims``.
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    ValueError
        If ``engine`` is neither ``numpy`` nor ``fftw``

    Notes
    -----
    Refer to [1]_ for the theoretical and implementation details.

    .. [1] Andersson, F and Robertsson J. "Fast :math:`\tau-p` transforms by
        chirp modulation", Geophysics, vol 84, NO.1, pp. A13-A17, 2019.

    """

    def __init__(
        self,
        taxis: NDArray,
        hyaxis: NDArray,
        hxaxis: NDArray,
        pmax: NDArray,
        engine: Literal["numpy", "fftw"] = "numpy",
        dtype: DTypeLike = "float64",
        name: str = "C",
        **kwargs_fftw,
    ):
        dims = len(hyaxis), len(hxaxis), len(taxis)
        super().__init__(dtype=np.dtype(dtype), dims=dims, dimsd=dims, name=name)

        self.ny, self.nx, self.nt = self.dims
        self.dt = taxis[1] - taxis[0]
        self.dy = hyaxis[1] - hyaxis[0]
        self.dx = hxaxis[1] - hxaxis[0]
        self.pmax = pmax
        self.engine = engine
        if self.engine not in ["fftw", "numpy"]:
            msg = "`engine` must be numpy or fftw"
            raise ValueError(msg)
        self.kwargs_fftw = kwargs_fftw

    @reshaped
    def _matvec(self, x: NDArray) -> NDArray:
        if self.engine == "fftw" and pyfftw_message is None:
            return _chirp_radon_3d_fftw(
                x, self.dt, self.dy, self.dx, self.pmax, mode="f", **self.kwargs_fftw
            )
        return _chirp_radon_3d(x, self.dt, self.dy, self.dx, self.pmax, mode="f")

    @reshaped
    def _rmatvec(self, x: NDArray) -> NDArray:
        if self.engine == "fftw" and pyfftw_message is None:
            return _chirp_radon_3d_fftw(
                x, self.dt, self.dy, self.dx, self.pmax, mode="a", **self.kwargs_fftw
            )
        return _chirp_radon_3d(x, self.dt, self.dy, self.dx, self.pmax, mode="a")

    def inverse(self, x: NDArray) -> NDArray:
        x = x.reshape(self.dimsd)
        if self.engine == "fftw" and pyfftw_message is None:
            y = _chirp_radon_3d_fftw(
                x, self.dt, self.dy, self.dx, self.pmax, mode="i", **self.kwargs_fftw
            )
        else:
            y = _chirp_radon_3d(x, self.dt, self.dy, self.dx, self.pmax, mode="i")
        return y.ravel()
