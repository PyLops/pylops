__all__ = [
    "IntNDArray",
    "NDArray",
    "ArrayLike",
    "ArrayProtocol",
    "ArrayNamespace",
    "InputDimsLike",
    "SamplingLike",
    "ShapeLike",
    "DTypeLike",
    "TensorTypeLike",
]

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.pool import Pool
from typing import Any, Literal, Protocol, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt

# numpy generic types
NDArray = npt.NDArray[np.number]
ArrayLike = npt.ArrayLike
IntNDArray = npt.NDArray[np.integer]


class ArrayProtocol(Protocol):
    """Minimal structural protocol for NumPy and Array API compatible arrays."""

    @property
    def dtype(self) -> Any: ...

    @property
    def shape(self) -> tuple[int | None, ...]: ...

    @property
    def ndim(self) -> int: ...

    @property
    def T(self) -> "ArrayProtocol": ...

    def __getitem__(self, key: Any, /) -> Any: ...

    def __add__(self, other: Any, /) -> Any: ...

    def __radd__(self, other: Any, /) -> Any: ...

    def __sub__(self, other: Any, /) -> Any: ...

    def __rsub__(self, other: Any, /) -> Any: ...

    def __mul__(self, other: Any, /) -> Any: ...

    def __rmul__(self, other: Any, /) -> Any: ...

    def __truediv__(self, other: Any, /) -> Any: ...

    def __rtruediv__(self, other: Any, /) -> Any: ...

    def __pow__(self, other: Any, /) -> Any: ...

    def __neg__(self) -> Any: ...


_ArrayT = TypeVar("_ArrayT", bound=ArrayProtocol)


class ArrayNamespace(Protocol):
    """Minimal structural protocol for an Array API module namespace."""

    def asarray(
        self, obj: Any, /, *, dtype: Any = None, copy: bool | None = None
    ) -> ArrayProtocol: ...

    def astype(
        self, x: ArrayProtocol, dtype: Any, /, *, copy: bool = True
    ) -> ArrayProtocol: ...

    def zeros(
        self, shape: int | tuple[int, ...], /, *, dtype: Any = None, device: Any = None
    ) -> ArrayProtocol: ...

    def zeros_like(
        self, x: ArrayProtocol, /, *, dtype: Any = None, device: Any = None
    ) -> ArrayProtocol: ...

    def ones(
        self, shape: int | tuple[int, ...], /, *, dtype: Any = None, device: Any = None
    ) -> ArrayProtocol: ...

    def ones_like(
        self, x: ArrayProtocol, /, *, dtype: Any = None, device: Any = None
    ) -> ArrayProtocol: ...

    def reshape(self, x: _ArrayT, /, shape: tuple[int, ...]) -> _ArrayT: ...

    def permute_dims(
        self, x: ArrayProtocol, /, axes: tuple[int, ...]
    ) -> ArrayProtocol: ...

    def flip(
        self, x: ArrayProtocol, /, *, axis: int | tuple[int, ...] | None = None
    ) -> ArrayProtocol: ...

    def conj(self, x: ArrayProtocol, /) -> ArrayProtocol: ...

    def real(self, x: _ArrayT, /) -> _ArrayT: ...

    def imag(self, x: ArrayProtocol, /) -> ArrayProtocol: ...

    def sum(
        self,
        x: ArrayProtocol,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        dtype: Any = None,
        keepdims: bool = False,
    ) -> ArrayProtocol: ...

    def stack(
        self, arrays: Sequence[ArrayProtocol], /, *, axis: int = 0
    ) -> ArrayProtocol: ...

    def cumulative_sum(
        self,
        x: ArrayProtocol,
        /,
        *,
        axis: int | None = None,
        dtype: Any = None,
        include_initial: bool = False,
    ) -> ArrayProtocol: ...

    def isdtype(self, dtype: Any, kind: str | tuple[str, ...]) -> bool: ...

    def multiply(self, x1: Any, x2: Any, /) -> ArrayProtocol: ...

    def subtract(self, x1: Any, x2: Any, /) -> ArrayProtocol: ...

    def divide(self, x1: Any, x2: Any, /) -> ArrayProtocol: ...

    def matmul(self, x1: ArrayProtocol, x2: ArrayProtocol, /) -> ArrayProtocol: ...

    def take(
        self, x: ArrayProtocol, indices: ArrayProtocol, /, *, axis: int | None = None
    ) -> ArrayProtocol: ...

    def arange(
        self,
        start: int | float,
        /,
        stop: int | float | None = None,
        step: int | float = 1,
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> ArrayProtocol: ...

    def __getattr__(self, name: str) -> Any: ...


FloatingNDArray = npt.NDArray[np.floating]
InexactNDArray = npt.NDArray[np.inexact]  # float or complex

InputDimsLike = Sequence[int] | IntNDArray
SamplingLike = Sequence[float] | FloatingNDArray
ShapeLike = tuple[int, ...]
DTypeLike = npt.DTypeLike

# torch generic types
TensorTypeLike: TypeAlias = ArrayProtocol

# pylops specific types
Tctengine = Literal["cpu", "cuda"]
Tengine_nn = Literal["numpy", "numba"]
Tengine_nnc = Literal["numpy", "numba", "cuda"]
Tfftengine_ncj = Literal["numpy", "cupy", "jax"]
Tfftengine_ns = Literal["numpy", "scipy"]
Tfftengine_nsf = Literal["numpy", "scipy", "fftw"]
Tfftengine_nsm = Literal["numpy", "scipy", "mkl_fft"]
Tfftengine_nfsm = Literal["numpy", "fftw", "scipy", "mkl_fft"]
Tinoutengine = tuple[Tfftengine_ncj, Tfftengine_ncj]
Tmriengine = Literal["numpy", "jax"]

Tavolinearization = Literal["akirich", "fatti", "PS"]
Tctprojgeom = Literal["parallel", "fanflat"]
Tctprojectortype = Literal["strip", "line", "linear", "cuda"]
Tderivkind = Literal["forward", "centered", "backward"]
Tfftnorm = Literal["ortho", "none", "1/n"]
Tmrimask = Literal["vertical-reg", "vertical-uni", "radial-reg", "radial-uni"]
Tparallel_kind = Literal["multiproc", "multithread"]
Ttaper = Literal["hanning", "cosine", "cosine_square"]

Tbackend = Literal["numpy", "cupy"]
Tirlskind = Literal["data", "model", "datamodel"]
Tmemunit = Literal["B", "KB", "MB", "GB"]
Torthogonality = Literal["full", "isometry", "coisometry"]
Tsolverengine = Literal["scipy", "pylops"]
Tthreshkind = Literal[
    "hard",
    "soft",
    "half",
    "hard-percentile",
    "soft-percentile",
    "half-percentile",
]

Tpwdsmoothing = Literal["triangle", "boxcar"]
Tsampler = Literal["gaussian", "rayleigh", "rademacher", "unitvector"]
Tsampler2 = Literal["gaussian", "rayleigh", "rademacher"]

Tpool = Pool | ThreadPoolExecutor
