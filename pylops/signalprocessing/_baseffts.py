import warnings
from collections.abc import Sequence
from enum import Enum, auto
from functools import reduce

import numpy as np

from pylops.orthogonaloperator import OrthogonalOperator, _product_orthogonality
from pylops.utils._internal import (
    _raise_on_wrong_dtype,
    _value_or_sized_to_array,
    _value_or_sized_to_tuple,
)
from pylops.utils.backend import (
    get_complex_dtype,
    get_normalize_axis_index,
    get_real_dtype,
)
from pylops.utils.typing import (
    ArrayNamespace,
    ArrayProtocol,
    DTypeLike,
    InputDimsLike,
    NDArray,
    Torthogonality,
)


class _FFTNorms(Enum):
    ORTHO = auto()
    NONE = auto()
    ONE_OVER_N = auto()


def _swapaxes(
    xp: ArrayNamespace, x: ArrayProtocol, axis1: int, axis2: int
) -> ArrayProtocol:
    """Swap two axes using Array API permute_dims."""
    ndim = x.ndim
    a1 = axis1 % ndim
    a2 = axis2 % ndim
    if a1 == a2:
        return x
    perm = list(range(ndim))
    perm[a1], perm[a2] = perm[a2], perm[a1]
    return xp.permute_dims(x, tuple(perm))


def _ensure_complex(xp: ArrayNamespace, x: ArrayProtocol) -> ArrayProtocol:
    """Promote real floating arrays to matching complex dtype for Array API fft."""
    if not xp.isdtype(x.dtype, "complex floating"):
        cdtype = xp.complex64 if x.dtype == xp.float32 else xp.complex128
        return xp.astype(x, cdtype)
    return x


def _fft_orthogonality(
    dims: Sequence[int],
    nffts: Sequence[int],
    norm: _FFTNorms,
    real: bool,
    clinear: bool,
) -> Torthogonality | None:
    """Orthogonality of FFT operators

    FFT operators are orthogonal only for ``norm="ortho"``. Along each axis,
    the transform is ``"full"`` when ``nfft=n``, an ``"isometry"`` (zero-padding
    followed by FFT) when ``nfft>n``, and a ``"coisometry"`` (truncation
    followed by FFT) when ``nfft<n``, whilst the real FFT along the last axis
    is an ``"isometry"`` when ``nfft>=n`` and is not orthogonal otherwise.
    The orthogonality of the N-dimensional transform is obtained by combining
    that of each axis. Finally, an operator acting on real-valued inputs
    (``clinear=False``) cannot span the entire complex-valued data space,
    so it is at most an ``"isometry"``.

    Parameters
    ----------
    dims : :obj:`list`
        Number of samples along each axis where the FFT is applied
    nffts : :obj:`list`
        Number of samples in the Fourier domain along each axis
    norm : :obj:`_FFTNorms`
        Normalization of the FFT
    real : :obj:`bool`
        Real FFT along the last axis
    clinear : :obj:`bool`
        Operator is complex-linear

    Returns
    -------
    orthogonality : :obj:`str` or :obj:`None`
        Orthogonality of the operator

    """
    if norm is not _FFTNorms.ORTHO:
        return None
    orthogonalities: list[Torthogonality | None] = [
        "full" if nfft == n else "isometry" if nfft > n else "coisometry"
        for n, nfft in zip(dims, nffts, strict=True)
    ]
    if real:
        orthogonalities[-1] = "isometry" if nffts[-1] >= dims[-1] else None
    orthogonality = reduce(_product_orthogonality, orthogonalities)
    if not clinear:
        orthogonality = _product_orthogonality(orthogonality, "isometry")
    return orthogonality


class _BaseFFT(OrthogonalOperator):
    """Base class for one dimensional Fast-Fourier Transform"""

    def __init__(
        self,
        dims: int | InputDimsLike,
        axis: int = -1,
        nfft: int | None = None,
        sampling: float = 1.0,
        norm: str = "ortho",
        real: bool = False,
        ifftshift_before: bool = False,
        fftshift_after: bool = False,
        dtype: DTypeLike = "complex128",
    ):
        dims = _value_or_sized_to_array(dims)
        _raise_on_wrong_dtype(dims, np.integer, "dims")

        self.ndims = len(dims)

        axes = _value_or_sized_to_array(axis)
        _raise_on_wrong_dtype(axes, np.integer, "axis")
        self.axis = get_normalize_axis_index()(axes[0], self.ndims)

        if nfft is None:
            self.nfft = dims[self.axis]
        else:
            nffts = _value_or_sized_to_array(nfft)
            _raise_on_wrong_dtype(nffts, np.integer, "nfft")
            self.nfft = nffts[0]

        # Check if the user provided nfft smaller than n (size of signal in
        # original domain). If so, raise a warning as this is unlikely a
        # wanted behavior (since FFT routines cut some of the input signal
        # before applying fft, which is lost forever) and set a flag such that
        # a padding is applied after ifft
        self.doifftpad = False
        if self.nfft < dims[self.axis]:
            self.doifftpad = True
            self.ifftpad = [(0, 0)] * self.ndims
            self.ifftpad[self.axis] = (0, dims[self.axis] - self.nfft)
            warnings.warn(
                f"nfft={self.nfft} has been selected to be smaller than the size of "
                f"the original signal (dims[axis]={dims[axis]}).\n"
                "This is rarely intended behavior as the original signal will be "
                "truncated prior to applying FFT. "
                "If this is the required behaviour ignore this message.",
                stacklevel=True,
            )

        if norm == "ortho":
            self.norm = _FFTNorms.ORTHO
        elif norm == "none":
            self.norm = _FFTNorms.NONE
        elif norm.lower() == "1/n":
            self.norm = _FFTNorms.ONE_OVER_N
        elif norm == "backward":
            msg = 'To use no scaling on the forward transform, use "none". Note that in this case, the adjoint transform will *not* have a 1/n scaling.'
            raise ValueError(msg)
        elif norm == "forward":
            msg = 'To use 1/n scaling on the forward transform, use "1/n". Note that in this case, the adjoint transform will *also* have a 1/n scaling.'
            raise ValueError(msg)
        else:
            msg = f"`norm`={norm} is not one of 'ortho', 'none' or '1/n'"
            raise ValueError(msg)

        self.real = real
        self.ifftshift_before = ifftshift_before

        self.f = (
            np.fft.rfftfreq(self.nfft, d=sampling)
            if real
            else np.fft.fftfreq(self.nfft, d=sampling)
        )
        self.fftshift_after = fftshift_after
        if self.fftshift_after:
            if self.real:
                warnings.warn(
                    "Using fftshift_after with real=True. fftshift should only be applied after a complex FFT. "
                    "This is rarely intended behavior but if it is, ignore this message.",
                    stacklevel=2,
                )
            self.f = np.fft.fftshift(self.f)

        dimsd = list(dims)
        dimsd[self.axis] = self.nfft // 2 + 1 if self.real else self.nfft

        # Find types to enforce to forward and adjoint outputs. This is
        # required as np.fft.fft always returns complex128 even if input is
        # float32 or less. Moreover, when choosing real=True, the type of the
        # adjoint output is forced to be real even if the provided dtype
        # is complex.
        self.rdtype = get_real_dtype(dtype) if self.real else np.dtype(dtype)
        self.cdtype = get_complex_dtype(dtype)
        clinear = False if self.real or np.issubdtype(dtype, np.floating) else True
        super().__init__(
            dtype=self.cdtype,
            dims=tuple(int(d) for d in dims),
            dimsd=tuple(int(d) for d in dimsd),
            clinear=clinear,
        )

        self.ortkind = _fft_orthogonality(
            [dims[self.axis]], [self.nfft], self.norm, self.real, clinear
        )

        self._norm_kwargs: dict[str, str | None] = {"norm": None}
        if self.norm is _FFTNorms.ORTHO:
            self._norm_kwargs["norm"] = "ortho"
        elif self.norm is _FFTNorms.NONE:
            self._scale = float(self.nfft)
        elif self.norm is _FFTNorms.ONE_OVER_N:
            self._scale = 1.0 / float(self.nfft)
        self.slice = tuple(
            [slice(None, None)] * (len(self.dims) - 1)
            + [slice(1, 1 + (int(self.nfft) - 1) // 2)]
        )

    def __truediv__(
        self,
        y: NDArray,
        niter: int = 100,
        densesolver: str = "scipy",
    ) -> NDArray:
        if np.isscalar(y):
            return super().__truediv__(y)
        if self.norm is not _FFTNorms.ORTHO:
            return self._rmatvec(y) / self._scale
        return self._rmatvec(y)

    def _matvec(self, x: NDArray) -> NDArray:
        msg = "_BaseFFT does not provide _matvec. It must be implemented separately."
        raise NotImplementedError(msg)

    def _rmatvec(self, x: NDArray) -> NDArray:
        msg = "_BaseFFT does not provide _rmatvec. It must be implemented separately."
        raise NotImplementedError(msg)


class _BaseFFTND(OrthogonalOperator):
    """Base class for N-dimensional fast Fourier Transform"""

    def __init__(
        self,
        dims: int | InputDimsLike,
        axes: int | InputDimsLike | None = None,
        nffts: int | InputDimsLike | None = None,
        sampling: float | Sequence[float] = 1.0,
        norm: str = "ortho",
        real: bool = False,
        ifftshift_before: bool = False,
        fftshift_after: bool = False,
        dtype: DTypeLike = "complex128",
    ):
        dims = _value_or_sized_to_array(dims)
        _raise_on_wrong_dtype(dims, np.integer, "dims")

        self.ndims = len(dims)

        axes = _value_or_sized_to_array(axes)
        _raise_on_wrong_dtype(axes, np.integer, "axes")
        self.axes = np.array([get_normalize_axis_index()(d, self.ndims) for d in axes])
        self.naxes = len(self.axes)
        if self.naxes != len(np.unique(self.axes)):
            warnings.warn(
                "At least one direction is repeated. This may cause unexpected results.",
                stacklevel=2,
            )

        nffts = _value_or_sized_to_array(nffts, repeat=self.naxes)
        if any(n is None for n in nffts):  # Found None(s) in nffts
            nffts = np.array(
                [dims[d] if n is None else n for d, n in zip(axes, nffts, strict=True)],
                dtype=dims.dtype,
            )
        _raise_on_wrong_dtype(nffts, np.integer, "nffts")
        self.nffts = _value_or_sized_to_tuple(
            nffts
        )  # tuple is strictly needed for cupy

        sampling = _value_or_sized_to_array(sampling, repeat=self.naxes)
        if np.issubdtype(sampling.dtype, np.integer):  # Promote to float64 if integer
            sampling = sampling.astype(np.float64)
        self.sampling = sampling
        _raise_on_wrong_dtype(self.sampling, np.floating, "sampling")

        self.ifftshift_before = _value_or_sized_to_array(
            ifftshift_before, repeat=self.naxes
        )
        _raise_on_wrong_dtype(self.ifftshift_before, bool, "ifftshift_before")

        self.fftshift_after = _value_or_sized_to_array(
            fftshift_after, repeat=self.naxes
        )
        _raise_on_wrong_dtype(self.fftshift_after, bool, "fftshift_after")

        self._ifftshift_before_axes: tuple[int, ...] = tuple(
            int(a) for a, s in zip(self.axes, self.ifftshift_before, strict=True) if s
        )
        self._fftshift_after_axes: tuple[int, ...] = tuple(
            int(a) for a, s in zip(self.axes, self.fftshift_after, strict=True) if s
        )

        if (
            self.naxes != len(self.nffts)
            or self.naxes != len(self.sampling)
            or self.naxes != len(self.ifftshift_before)
            or self.naxes != len(self.fftshift_after)
        ):
            msg = (
                "`axes`, `nffts`, `sampling`, `ifftshift_before` and "
                "`fftshift_after` must the have same number of elements. Received "
                f"{self.naxes}, {len(self.nffts)}, {len(self.sampling)}, "
                f"{len(self.ifftshift_before)} and {len(self.fftshift_after)}, "
                "respectively."
            )
            raise ValueError(msg)

        # Check if the user provided nfft smaller than n. See _BaseFFT for
        # details
        nfftshort = [
            nfft < dims[direction]
            for direction, nfft in zip(self.axes, self.nffts, strict=True)
        ]
        self.doifftpad = any(nfftshort)
        if self.doifftpad:
            self.ifftpad = [(0, 0)] * self.ndims
            for idir, (direction, nfshort) in enumerate(
                zip(self.axes, nfftshort, strict=True)
            ):
                if nfshort:
                    self.ifftpad[direction] = (
                        0,
                        dims[direction] - self.nffts[idir],
                    )
            warnings.warn(
                f"nffts in directions {np.where(nfftshort)[0]} have been selected to be smaller than the size of the original signal. "
                "This is rarely intended behavior as the original signal will be truncated prior to applying fft, "
                f"if this is the required behaviour ignore this message.",
                stacklevel=2,
            )

        if norm == "ortho":
            self.norm = _FFTNorms.ORTHO
        elif norm == "none":
            self.norm = _FFTNorms.NONE
        elif norm.lower() == "1/n":
            self.norm = _FFTNorms.ONE_OVER_N
        elif norm == "backward":
            msg = 'To use no scaling on the forward transform, use "none". Note that in this case, the adjoint transform will *not* have a 1/n scaling.'
            raise ValueError(msg)
        elif norm == "forward":
            msg = 'To use 1/n scaling on the forward transform, use "1/n". Note that in this case, the adjoint transform will *also* have a 1/n scaling.'
            raise ValueError(msg)
        else:
            msg = f"`norm`={norm} is not one of 'ortho', 'none' or '1/n'"
            raise ValueError(msg)

        self.real = real

        fs = [
            np.fft.fftshift(np.fft.fftfreq(n, d=s))
            if fftshift
            else np.fft.fftfreq(n, d=s)
            for n, s, fftshift in zip(
                self.nffts, self.sampling, self.fftshift_after, strict=True
            )
        ]
        if self.real:
            fs[-1] = np.fft.rfftfreq(self.nffts[-1], d=self.sampling[-1])
            if self.fftshift_after[-1]:
                warnings.warn(
                    "Using real=True and fftshift_after on the last direction. "
                    "fftshift should only be applied on directions with negative "
                    "and positive frequencies. When using FFTND with real=True, "
                    "are all directions except the last. If you wish to proceed "
                    "applying fftshift on a frequency axis with only positive "
                    "frequencies, ignore this message.",
                    stacklevel=2,
                )
                fs[-1] = np.fft.fftshift(fs[-1])
        self.fs = tuple(fs)
        dimsd = np.array(dims)
        dimsd[self.axes] = self.nffts
        if self.real:
            dimsd[self.axes[-1]] = self.nffts[-1] // 2 + 1

        # Find types to enforce to forward and adjoint outputs. This is
        # required as np.fft.fft always returns complex128 even if input is
        # float32 or less. Moreover, when choosing real=True, the type of the
        # adjoint output is forced to be real even if the provided dtype
        # is complex.
        self.rdtype = get_real_dtype(dtype) if self.real else np.dtype(dtype)
        self.cdtype = get_complex_dtype(dtype)
        clinear = False if self.real or np.issubdtype(dtype, np.floating) else True
        super().__init__(
            dtype=self.cdtype,
            dims=tuple(int(d) for d in dims),
            dimsd=tuple(int(d) for d in dimsd),
            clinear=clinear,
        )

        self.ortkind = _fft_orthogonality(
            [dims[ax] for ax in self.axes], self.nffts, self.norm, self.real, clinear
        )

        self._norm_kwargs: dict[str, str | None] = {"norm": None}
        if self.norm is _FFTNorms.ORTHO:
            self._norm_kwargs["norm"] = "ortho"
        elif self.norm is _FFTNorms.NONE:
            self._scale = float(np.prod(self.nffts))
        elif self.norm is _FFTNorms.ONE_OVER_N:
            self._scale = 1.0 / float(np.prod(self.nffts))
        self.slice = tuple(
            [slice(None, None)] * (len(self.dims) - 1)
            + [slice(1, 1 + (int(self.nffts[-1]) - 1) // 2)]
        )

    def __truediv__(
        self,
        y: NDArray,
        niter: int = 100,
        densesolver: str = "scipy",
    ) -> NDArray:
        if np.isscalar(y):
            return super().__truediv__(y)
        if self.norm is not _FFTNorms.ORTHO:
            return self._rmatvec(y) / self._scale
        return self._rmatvec(y)

    def _matvec(self, x: NDArray) -> NDArray:
        msg = "_BaseFFT does not provide _matvec. It must be implemented separately."
        raise NotImplementedError(msg)

    def _rmatvec(self, x: NDArray) -> NDArray:
        msg = "_BaseFFT does not provide _rmatvec. It must be implemented separately."
        raise NotImplementedError(msg)
