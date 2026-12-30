__all__ = [
    "get_module",
    "get_module_name",
    "get_array_module",
    "array_namespace",
    "array_copy",
    "array_concat",
    "array_pad",
    "array_swapaxes",
    "array_vdot",
    "array_vector_norm",
    "array_zeros",
    "supports_preallocate",
    "xp_float_to_complex",
    "xp_capabilities",
    "get_normalize_axis_index",
    "get_convolve",
    "get_fftconvolve",
    "get_oaconvolve",
    "get_correlate",
    "get_add_at",
    "get_sliding_window_view",
    "get_block_diag",
    "get_toeplitz",
    "get_gaussian_filter",
    "get_csc_matrix",
    "get_csr_matrix",
    "get_dia_matrix",
    "get_sparse_eye",
    "get_lstsq",
    "get_sp_fft",
    "get_eigvals",
    "get_eigsh",
    "get_lobpcg",
    "get_complex_dtype",
    "get_real_dtype",
    "to_cupy",
    "to_numpy",
    "to_numpy_dtype",
    "to_cupy_conditional",
    "to_numpy_conditional",
    "inplace_set",
    "inplace_add",
    "inplace_multiply",
    "inplace_divide",
    "randn",
]

from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any, TypeVar

import numpy as np
import scipy.fft as sp_fft
from array_api_compat import (
    array_namespace as _compat_array_namespace,
)
from array_api_compat import device as _compat_device
from array_api_compat import (
    is_cupy_namespace,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
)
from array_api_extra import at as _xpx_at
from array_api_extra import pad as _xpx_pad
from scipy.linalg import block_diag, eigvals, lstsq, toeplitz
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve, correlate, fftconvolve, oaconvolve
from scipy.sparse import csc_matrix, csr_matrix, dia_matrix, eye
from scipy.sparse.linalg import eigsh, lobpcg

from pylops.utils import deps
from pylops.utils.typing import (
    ArrayLike,
    ArrayNamespace,
    ArrayProtocol,
    ArrayT,
    DTypeLike,
    NDArray,
    Tfftengine_ncj,
)

if deps.cupy_enabled:
    import cupy as cp
    import cupyx
    import cupyx.scipy.fft as cp_fft
    from cupy.linalg import eigvals as cp_eigvals
    from cupyx.scipy.linalg import block_diag as cp_block_diag
    from cupyx.scipy.linalg import toeplitz as cp_toeplitz
    from cupyx.scipy.ndimage import gaussian_filter as cp_gaussian_filter
    from cupyx.scipy.signal import convolve as cp_convolve
    from cupyx.scipy.signal import correlate as cp_correlate
    from cupyx.scipy.signal import fftconvolve as cp_fftconvolve
    from cupyx.scipy.signal import oaconvolve as cp_oaconvolve
    from cupyx.scipy.sparse import csc_matrix as cp_csc_matrix
    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
    from cupyx.scipy.sparse import dia_matrix as cp_dia_matrix
    from cupyx.scipy.sparse import eye as cp_eye
    from cupyx.scipy.sparse.linalg import eigsh as cp_eigsh
    from cupyx.scipy.sparse.linalg import lobpcg as cp_lobpcg

if deps.jax_enabled:
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import block_diag as jnp_block_diag
    from jax.scipy.linalg import toeplitz as jnp_toeplitz
    from jax.scipy.signal import convolve as j_convolve
    from jax.scipy.signal import fftconvolve as j_fftconvolve

# need to check numpy version since the namespace of normalize_axis_index
# changed from numpy>=2.0.0
np_version = np.__version__.split(".")
if int(np_version[0]) > 1:
    from numpy.lib.array_utils import normalize_axis_index
else:
    from numpy.core.multiarray import normalize_axis_index


def get_module(backend: Tfftengine_ncj = "numpy") -> ModuleType:
    """Returns correct numerical module based on backend string

    Parameters
    ----------
    backend : :obj:`str`, optional
        Backend used for dot test computations (``numpy`` or ``cupy`` or ``jax``). This
        parameter will be used to choose how to create the random vectors.

    Returns
    -------
    mod : :obj:`callable`
        Module to be used to process array (:mod:`numpy` or :mod:`cupy` or :mod:`jax`)

    """
    if backend == "numpy":
        ncp = np
    elif backend == "cupy":
        ncp = cp
    elif backend == "jax":
        ncp = jnp
    else:
        msg = f"The provided backend must be numpy, cupy, or jax, got {backend}"
        raise ValueError(msg)
    return ncp


def get_module_name(mod: ModuleType) -> str:
    """Returns name of numerical module based on input numerical module

    Parameters
    ----------
    mod : :obj:`callable`
        Module to be used to process array (:mod:`numpy` or :mod:`cupy` or :mod:`jax`)

    Returns
    -------
    backend : :obj:`str`, optional
        Backend used for dot test computations (``numpy`` or ``cupy`` or ``jax``). This
        parameter will be used to choose how to create the random vectors.

    """
    if is_numpy_namespace(mod):
        backend = "numpy"
    elif deps.cupy_enabled and is_cupy_namespace(mod):
        backend = "cupy"
    elif deps.jax_enabled and is_jax_namespace(mod):
        backend = "jax"
    else:
        msg = f"The provided module must be numpy, cupy, or jax, got {mod}"
        raise ValueError(msg)
    return backend


def array_namespace(*xs: ArrayProtocol) -> ArrayNamespace:
    """Return the typed Array API namespace for the provided arrays."""
    raw: Any = _compat_array_namespace(*xs)
    ns: ArrayNamespace = raw
    return ns


def array_swapaxes(x: ArrayT, axis1: int, axis2: int) -> ArrayT:
    """Swap two axes of ``x`` using ``permute_dims``."""
    xp = array_namespace(x)
    axes = list(range(x.ndim))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    return xp.permute_dims(x, tuple(axes))


def array_vdot(a: ArrayProtocol, b: ArrayProtocol) -> Any:
    """Compute ``sum(a * conj(b))`` using the common Array API namespace."""
    xp = array_namespace(a, b)
    return xp.sum(a * xp.conj(b))


def array_copy(x: ArrayT) -> ArrayT:
    """Return a copy of ``x`` across NumPy, CuPy, JAX, and Array API backends."""
    if deps.array_api_enabled:
        res: ArrayT = array_namespace(x).asarray(x, copy=True)
        return res
    copy: ArrayT = x.copy()  # type: ignore[attr-defined]
    return copy


def array_concat(arrays: Sequence[ArrayT], axis: int = 0) -> ArrayT:
    """Concatenate ``arrays`` along ``axis`` across NumPy, CuPy, JAX, and Array API backends."""
    if deps.array_api_enabled:
        res: ArrayT = array_namespace(*arrays).concat(arrays, axis=axis)
        return res
    out: ArrayT = get_array_module(arrays[0]).concatenate(arrays, axis=axis)
    return out


def array_vector_norm(x: ArrayProtocol, order: int | float = 2) -> Any:
    """Compute vector norm of ``x`` across NumPy, CuPy, JAX, and Array API backends."""
    if deps.array_api_enabled:
        return array_namespace(x).linalg.vector_norm(x, ord=order)
    ncp = get_array_module(x)
    return ncp.linalg.norm(x) if order == 2 else ncp.linalg.norm(x, ord=order)


def array_zeros(
    x: ArrayT,
    shape: int | tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
) -> ArrayT:
    """Allocate a zero array matching ``x``'s namespace and device.

    When ``PYLOPS_ARRAY_API=1``, uses ``x.dtype`` and ``device(x)`` so
    allocations stay on the same backend and device as ``x``.
    When ``PYLOPS_ARRAY_API=0``, uses ``dtype`` if provided, otherwise
    ``x.dtype``.
    """
    if deps.array_api_enabled:
        xp = array_namespace(x)
        if shape is None:
            return xp.zeros_like(x)
        res: ArrayT = xp.zeros(shape, dtype=x.dtype, device=_compat_device(x))
        return res
    out: ArrayT = get_array_module(x).zeros(
        x.shape if shape is None else shape,
        dtype=x.dtype if dtype is None else dtype,
    )
    return out


def array_pad(x: ArrayT, pad_width: Any) -> ArrayT:
    """Zero-pad ``x`` across NumPy, CuPy, JAX, and Array API backends."""
    if deps.array_api_enabled:
        x_any: Any = x
        padded: Any = _xpx_pad(x_any, pad_width)
        res: ArrayT = padded
        return res
    out: ArrayT = get_array_module(x).pad(x, pad_width)
    return out


def supports_preallocate(x: ArrayProtocol) -> bool:
    """Return ``True`` if ``x`` supports in-place ``out=`` preallocation."""
    if deps.array_api_enabled:
        return False
    return not (deps.jax_enabled and isinstance(x, jnp.ndarray))


def xp_float_to_complex(dtype: DTypeLike, xp: ModuleType | None = None) -> Any:
    """Return the complex dtype matching the precision of floating ``dtype``."""
    if xp is not None:
        return (xp.ones(1, dtype=dtype) + 1j * xp.ones(1, dtype=dtype)).dtype
    return get_complex_dtype(dtype)


_CapT = TypeVar("_CapT")
_XP_CAPABILITIES_ATTR = "__xp_capabilities__"


def xp_capabilities(
    *,
    skip_backends: tuple[tuple[str, str], ...] = (),
    xfail_backends: tuple[tuple[str, str], ...] = (),
    cpu_only: bool = False,
    np_only: bool = False,
    reason: str | None = None,
    exceptions: tuple[str, ...] = (),
    allow_dask_compute: bool = False,
    jax_jit: bool = True,
) -> Callable[[_CapT], _CapT]:
    """Attach Array API capability metadata to an operator, solver, or method.

    Adapted from ``scipy._lib._array_api.xp_capabilities``,
    this decorator records backend/execution metadata on ``obj.__xp_capabilities__``
    with zero runtime overhead so tests and docs can inspect support declaratively.
    """
    capabilities: dict[str, Any] = {
        "skip_backends": skip_backends,
        "xfail_backends": xfail_backends,
        "cpu_only": cpu_only,
        "np_only": np_only,
        "reason": reason,
        "exceptions": exceptions,
        "allow_dask_compute": allow_dask_compute,
        "jax_jit": jax_jit,
    }

    def decorator(obj: _CapT) -> _CapT:
        setattr(obj, _XP_CAPABILITIES_ATTR, capabilities)
        return obj

    return decorator


def get_array_module(x: Any) -> Any:
    """Returns correct numerical module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    mod : :obj:`callable`
        Module to be used to process array
        (:mod:`numpy`, :mod:`cupy`, or , :mod:`jax`)

    """
    if deps.array_api_enabled:
        return array_namespace(x)
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return jnp
        elif deps.cupy_enabled:
            return cp.get_array_module(x)
        else:
            return np
    else:
        return np


def get_normalize_axis_index() -> Callable:
    """Returns correct normalize_axis_index module based on numpy version

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    return normalize_axis_index


def get_convolve(x: ArrayLike) -> Callable:
    """Returns correct convolve module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return j_convolve
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_convolve
        else:
            return convolve
    else:
        return convolve


def get_fftconvolve(x: ArrayLike) -> Callable:
    """Returns correct fftconvolve module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return j_fftconvolve
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_fftconvolve
        else:
            return fftconvolve
    else:
        return fftconvolve


def get_oaconvolve(x: ArrayLike) -> Callable:
    """Returns correct oaconvolve module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            msg = "oaconvolve not implemented in jax. Consider using a different option..."
            raise NotImplementedError(msg)
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_oaconvolve
        else:
            return oaconvolve
    else:
        return oaconvolve


def get_correlate(x: ArrayLike) -> Callable:
    """Returns correct correlate module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return jax.scipy.signal.correlate
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_correlate
        else:
            return correlate
    else:
        return correlate


def get_add_at(x: ArrayLike) -> Callable:
    """Returns correct add.at module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return np.add.at

    if cp.get_array_module(x) == np:
        return np.add.at
    else:
        return cupyx.scatter_add


def get_sliding_window_view(x: ArrayLike) -> Callable:
    """Returns correct sliding_window_view module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return np.lib.stride_tricks.sliding_window_view

    if cp.get_array_module(x) == np:
        return np.lib.stride_tricks.sliding_window_view
    else:
        return cp.lib.stride_tricks.sliding_window_view


def get_block_diag(x: ArrayLike) -> Callable:
    """Returns correct block_diag module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return jnp_block_diag
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_block_diag
        else:
            return block_diag
    else:
        return block_diag


def get_toeplitz(x: ArrayLike) -> Callable:
    """Returns correct toeplitz module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if deps.cupy_enabled or deps.jax_enabled:
        if deps.jax_enabled and isinstance(x, jnp.ndarray):
            return jnp_toeplitz
        elif deps.cupy_enabled and cp.get_array_module(x) == cp:
            return cp_toeplitz
        else:
            return toeplitz
    else:
        return toeplitz


def get_gaussian_filter(x: ArrayLike) -> Callable:
    """Returns correct gaussian_filter module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return gaussian_filter

    if cp.get_array_module(x) == np:
        return gaussian_filter
    else:
        return cp_gaussian_filter


def get_csc_matrix(x: ArrayLike) -> Callable:
    """Returns correct csc_matrix module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return csc_matrix

    if cp.get_array_module(x) == np:
        return csc_matrix
    else:
        return cp_csc_matrix


def get_csr_matrix(x: ArrayLike) -> Callable:
    """Returns correct csr_matrix module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return csr_matrix

    if cp.get_array_module(x) == np:
        return csr_matrix
    else:
        return cp_csr_matrix


def get_dia_matrix(x: ArrayLike) -> Callable:
    """Returns correct dia_matrix module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return dia_matrix

    if cp.get_array_module(x) == np:
        return dia_matrix
    else:
        return cp_dia_matrix


def get_sparse_eye(x: ArrayLike) -> Callable:
    """Returns correct sparse eye module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`cupy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return eye

    if cp.get_array_module(x) == np:
        return eye
    else:
        return cp_eye


def get_lstsq(x: ArrayLike) -> Callable:
    """Returns correct lstsq module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return lstsq

    if cp.get_array_module(x) == np:
        return lstsq
    else:
        return cp.linalg.lstsq


def get_sp_fft(x: ArrayLike) -> Callable:
    """Returns correct scipy.fft module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return sp_fft

    if cp.get_array_module(x) == np:
        return sp_fft
    else:
        return cp_fft


def get_eigvals(x: ArrayLike) -> Callable:
    """Returns correct eigvals module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return eigvals

    if cp.get_array_module(x) == np:
        return eigvals
    else:
        return cp_eigvals


def get_eigsh(x: ArrayLike) -> Callable:
    """Returns correct eigsh module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return eigsh

    if cp.get_array_module(x) == np:
        return eigsh
    else:
        return cp_eigsh


def get_lobpcg(x: ArrayLike) -> Callable:
    """Returns correct lobpcg module based on input

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array

    Returns
    -------
    f : :obj:`callable`
        Function to be used to process array

    """
    if not deps.cupy_enabled:
        return lobpcg

    if cp.get_array_module(x) == np:
        return lobpcg
    else:
        return cp_lobpcg


def get_complex_dtype(dtype: DTypeLike) -> DTypeLike:
    """Returns a complex type in the precision of the input type.

    Parameters
    ----------
    dtype : :obj:`numpy.dtype`
        Input dtype.

    Returns
    -------
    complex_dtype : :obj:`numpy.dtype`
        Complex output type.

    """
    return (np.ones(1, dtype=dtype) + 1j * np.ones(1, dtype=dtype)).dtype


def get_real_dtype(dtype: DTypeLike) -> DTypeLike:
    """Returns a real type in the precision of the input type.

    Parameters
    ----------
    dtype : :obj:`numpy.dtype`
        Input dtype.

    Returns
    -------
    real_dtype : :obj:`numpy.dtype`
        Real output type.
    """
    return np.real(np.ones(1, dtype)).dtype


def to_cupy(x: ArrayLike) -> ArrayLike:
    """Convert x to cupy array if cupy is available

    Parameters
    ----------
    x : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array to evaluate

    Returns
    -------
    x : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or :obj:`jax.Array`
        Converted array

    """
    if deps.cupy_enabled:
        if cp.get_array_module(x) != cp:
            x = cp.asarray(x)
    return x


def to_numpy_dtype(dtype: Any) -> np.dtype[Any]:
    """Convert a NumPy or Array API backend dtype to a :class:`numpy.dtype`."""
    try:
        return np.dtype(dtype)
    except TypeError:
        return np.dtype(str(dtype).split(".")[-1])


def to_numpy(x: ArrayLike) -> NDArray:
    """Convert x to numpy array

    Parameters
    ----------
    x : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or :obj:`jax.Array`
        Array to evaluate

    Returns
    -------
    x : :obj:`numpy.ndarray`
        Converted array

    """
    if deps.cupy_enabled:
        if cp.get_array_module(x) == cp:
            x = cp.asnumpy(x)
    if deps.jax_enabled:
        if isinstance(x, jnp.ndarray):
            x = np.array(x)
    return x


def to_cupy_conditional(x: Any, y: Any) -> Any:
    """Convert y to cupy array conditional to x being a cupy array

    When ``PYLOPS_ARRAY_API=1``, silent cross-backend transfers are disabled;
    mismatched array namespaces raise ``TypeError`` via
    :func:`array_namespace`.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Array to evaluate
    y : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Array to convert

    Returns
    -------
    y : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Converted array

    """
    if deps.array_api_enabled:
        array_namespace(y, x)
        return y
    if deps.cupy_enabled:
        if cp.get_array_module(x) == cp and cp.get_array_module(y) != cp:
            with cp.cuda.Device(x.device):
                y = cp.asarray(y)
    return y


def to_numpy_conditional(x: Any, y: Any) -> Any:
    """Convert y to numpy array conditional to x being a numpy array

    When ``PYLOPS_ARRAY_API=1``, silent cross-backend transfers are disabled;
    mismatched array namespaces raise ``TypeError`` via
    :func:`array_namespace`.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Array to evaluate
    y : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Array to convert

    Returns
    -------
    y : :obj:`numpy.ndarray`, :obj:`cupy.ndarray` or `jax.Array`
        Converted array

    """
    if deps.array_api_enabled:
        array_namespace(y, x)
        return y
    if deps.cupy_enabled:
        if cp.get_array_module(x) == np and cp.get_array_module(y) == cp:
            y = cp.asnumpy(y)
    if deps.jax_enabled:
        if isinstance(x, np.ndarray) and isinstance(y, jnp.ndarray):
            y = np.array(y)
    return y


def inplace_set(x: Any, y: ArrayT, idx: Any) -> ArrayT:
    """Perform inplace set based on input

    Delegates to ``array_api_extra.at`` across NumPy, CuPy, JAX, PyTorch,
    and other Array API compatible backends.

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Array whose values are placed at indices ``idx``
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array
    idx : :obj:`list` or slice/tuple
        Indices where values ``x`` are set

    Returns
    -------
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array

    """
    y_any: Any = y
    out_any: Any = _xpx_at(y_any)[idx].set(x)
    res: ArrayT = out_any
    return res


def inplace_add(
    x: Any,
    y: ArrayT,
    idx: Any,
    accumulate: bool = False,
) -> ArrayT:
    """Perform inplace add based on input

    Delegates to ``array_api_extra.at`` across NumPy, CuPy, JAX, PyTorch,
    and other Array API compatible backends. When ``accumulate=True``,
    uses backend-specific unbuffered scatter-add so repeated indices are
    accumulated rather than overwritten.

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Array to sum
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array
    idx : :obj:`list` or slice/tuple
        Indices to sum at
    accumulate : :obj:`bool`, optional
        Whether to accumulate values at repeated indices (``True``) or not
        (``False``). Defaults to ``False``.

    Returns
    -------
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array

    """
    y_any: Any = y
    if accumulate:
        if isinstance(y, np.ndarray):
            np.add.at(y, idx, x)
            return y
        if deps.cupy_enabled and isinstance(y, cp.ndarray):
            cp.add.at(y, idx, x)
            return y
        xp = array_namespace(y)
        if is_torch_namespace(xp):
            idx_tuple = idx if isinstance(idx, tuple) else (idx,)
            res_t: ArrayT = y_any.index_put_(idx_tuple, x, accumulate=True)
            return res_t
    out_any: Any = _xpx_at(y_any)[idx].add(x)
    res: ArrayT = out_any
    return res


def inplace_multiply(x: Any, y: ArrayT, idx: Any) -> ArrayT:
    """Perform inplace multiplication based on input

    Delegates to ``array_api_extra.at`` across NumPy, CuPy, JAX, PyTorch,
    and other Array API compatible backends.

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Array to multiply
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array
    idx : :obj:`list` or slice/tuple
        Indices to multiply at

    Returns
    -------
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array

    """
    y_any: Any = y
    out_any: Any = _xpx_at(y_any)[idx].multiply(x)
    res: ArrayT = out_any
    return res


def inplace_divide(x: Any, y: ArrayT, idx: Any) -> ArrayT:
    """Perform inplace division based on input

    Delegates to ``array_api_extra.at`` across NumPy, CuPy, JAX, PyTorch,
    and other Array API compatible backends.

    Parameters
    ----------
    x : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Array to divide by
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array
    idx : :obj:`list` or slice/tuple
        Indices to divide at

    Returns
    -------
    y : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Output array

    """
    y_any: Any = y
    out_any: Any = _xpx_at(y_any)[idx].divide(x)
    res: ArrayT = out_any
    return res


def randn(*n: int, backend: Tfftengine_ncj = "numpy") -> NDArray:
    """Returns randomly generated number

    Parameters
    ----------
    *n : :obj:`int`
        Number of samples to generate in each dimension
    backend : :obj:`str`, optional
        Backend used for dot test computations (``numpy`` or ``cupy``). This
        parameter will be used to choose how to create the random vectors.

    Returns
    -------
    x : :obj:`numpy.ndarray` or :obj:`jax.Array`
        Generated array

    """
    if backend == "numpy":
        x = np.random.randn(*n)
    elif backend == "cupy":
        x = cp.random.randn(*n)
    elif backend == "jax":
        x = jnp.array(np.random.randn(*n))
    else:
        msg = f"backend must be numpy, cupy, or jax, got {backend}"
        raise ValueError(msg)
    return x
