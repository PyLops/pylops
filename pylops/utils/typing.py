__all__ = [
    "IntNDArray",
    "NDArray",
    "ArrayLike",
    "ArrayProtocol",
    "ArrayT",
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
    def T(self: "ArrayT") -> "ArrayT": ...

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


ArrayT = TypeVar("ArrayT", bound=ArrayProtocol)


class ArrayNamespace(Protocol):
    """Minimal structural protocol for an Array API module namespace."""

    def asarray(
        self, obj: Any, /, *, dtype: Any = None, copy: bool | None = None
    ) -> Any: ...

    def astype(self, x: ArrayT, dtype: Any, /, *, copy: bool = True) -> ArrayT: ...

    def zeros(
        self, shape: int | tuple[int, ...], /, *, dtype: Any = None, device: Any = None
    ) -> Any: ...

    def zeros_like(
        self, x: ArrayT, /, *, dtype: Any = None, device: Any = None
    ) -> ArrayT: ...

    def ones(
        self, shape: int | tuple[int, ...], /, *, dtype: Any = None, device: Any = None
    ) -> Any: ...

    def ones_like(
        self, x: ArrayT, /, *, dtype: Any = None, device: Any = None
    ) -> ArrayT: ...

    def reshape(self, x: ArrayT, /, shape: tuple[int, ...]) -> ArrayT: ...

    def permute_dims(self, x: ArrayT, /, axes: tuple[int, ...]) -> ArrayT: ...

    def flip(
        self, x: ArrayT, /, *, axis: int | tuple[int, ...] | None = None
    ) -> ArrayT: ...

    def conj(self, x: ArrayT, /) -> ArrayT: ...

    def real(self, x: ArrayT, /) -> ArrayT: ...

    def imag(self, x: ArrayT, /) -> ArrayT: ...

    def sum(
        self,
        x: ArrayT,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        dtype: Any = None,
        keepdims: bool = False,
    ) -> ArrayT: ...

    def stack(self, arrays: Sequence[ArrayT], /, *, axis: int = 0) -> ArrayT: ...

    def cumulative_sum(
        self,
        x: ArrayT,
        /,
        *,
        axis: int | None = None,
        dtype: Any = None,
        include_initial: bool = False,
    ) -> ArrayT: ...

    def isdtype(self, dtype: Any, kind: str | tuple[str, ...]) -> bool: ...

    def multiply(self, x1: Any, x2: Any, /) -> Any: ...

    def subtract(self, x1: Any, x2: Any, /) -> Any: ...

    def divide(self, x1: Any, x2: Any, /) -> Any: ...

    def matmul(self, x1: Any, x2: Any, /) -> Any: ...

    def take(
        self, x: ArrayT, indices: ArrayProtocol, /, *, axis: int | None = None
    ) -> ArrayT: ...

    def arange(
        self,
        start: int | float,
        /,
        stop: int | float | None = None,
        step: int | float = 1,
        *,
        dtype: Any = None,
        device: Any = None,
    ) -> Any: ...

    def __hash__(self) -> int: ...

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
