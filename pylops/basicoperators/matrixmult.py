__all__ = ["MatrixMult"]

import logging
import warnings

import numpy as np
import scipy as sp
from scipy.sparse.linalg import inv

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import (
    array_namespace,
    get_array_module,
    to_numpy_dtype,
    xp_capabilities,
)
from pylops.utils.typing import DTypeLike, InputDimsLike, NDArray, ShapeLike

if deps.cupy_enabled:
    import cupyx

logger = logging.getLogger(__name__)


@xp_capabilities()
class MatrixMult(LinearOperator):
    r"""Matrix multiplication.

    Apply a dense or sparse matrix :math:`\mathbf{A}` in the forward direction
    and its conjugate transpose :math:`\mathbf{A}^H` in the adjoint direction.

    Parameters
    ----------
    A : :obj:`numpy.ndarray` or :obj:`scipy.sparse.spmatrix`
        Matrix.
    otherdims : :obj:`tuple`, optional
        Number of samples for each other dimension of model
        (model/data will be reshaped and ``A`` applied multiple times
        to each column of the model/data).
    forceflat : :obj:`bool`, optional
         .. versionadded:: 2.2.0

         Force an array to be flattened after matvec and rmatvec. Note that this is only
         required when `otherdims=None`, otherwise pylops will detect whether to
         return a 1d or nd array.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`).

    Attributes
    ----------
    dimsflatten : :obj:`tuple`
        Same as ``dims`` but with first dimension flattened (i.e.,
        defined as the product of ``otherdims``).
    dimsdflatten : :obj:`tuple`
        Same as ``dimsd`` but with first dimension flattened (i.e.,
        defined as the product of ``otherdims``).
    reshape : :obj:`bool`
        Whether to reshape the input prior to applying the matrix ``A``
        (when ``otherdims`` is provided) or not (when ``otherdims=None``).
    complex : :obj:`bool`
        Matrix has complex numbers (``True``) or not (``False``).
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.
    explicit : :obj:`bool`
        Operator contains a matrix that can be solved explicitly
        (``True``) or not (``False``).

    """

    def __init__(
        self,
        A: NDArray,
        otherdims: int | InputDimsLike | None = None,
        forceflat: bool | None = None,
        dtype: DTypeLike = "float64",
        name: str = "M",
    ) -> None:
        self.A = A
        if sp.sparse.issparse(A) or (
            deps.cupy_enabled and cupyx.scipy.sparse.issparse(A)
        ):
            self.complex = bool(np.issubdtype(A.dtype, np.complexfloating))
        else:
            xp = array_namespace(A)
            self.complex = bool(xp.isdtype(A.dtype, "complex floating"))
        dims: ShapeLike
        dimsd: ShapeLike
        if otherdims is None:
            dims, dimsd = (int(A.shape[1]),), (int(A.shape[0]),)
            self.reshape = False
            explicit = True
        else:
            otherdims_tuple = _value_or_sized_to_tuple(otherdims)
            self.otherdims = np.array(otherdims_tuple, dtype=int)
            dims = (int(self.A.shape[1]), *otherdims_tuple)
            dimsd = (int(self.A.shape[0]), *otherdims_tuple)
            self.dimsflatten = (int(self.A.shape[1]), int(np.prod(self.otherdims)))
            self.dimsdflatten = (int(self.A.shape[0]), int(np.prod(self.otherdims)))
            self.reshape = True
            explicit = False

        # Check if forceflat is needed and set it back to None otherwise
        if otherdims is not None and forceflat is not None:
            logger.warning(
                "Setting forceflat=None since otherdims!=None. "
                "PyLops will automatically detect whether to return "
                "a 1d or nd array based on the shape of the input "
                "array."
            )
            forceflat = None
        # Check dtype for correctness (upcast to complex when A is complex)
        np_dtype = to_numpy_dtype(dtype)
        if self.complex and not np.iscomplexobj(np.ones(1, dtype=np_dtype)):
            np_dtype = to_numpy_dtype(A.dtype)
            warnings.warn(
                "Matrix A is a complex object, dtype cast to %s" % np_dtype,
                stacklevel=2,
            )
        super().__init__(
            dtype=np_dtype,
            dims=dims,
            dimsd=dimsd,
            explicit=explicit,
            forceflat=forceflat,
            name=name,
        )

    def _matvec(self, x: NDArray) -> NDArray:
        ncp = get_array_module(x)
        if self.reshape:
            x = ncp.reshape(x, self.dimsflatten)
        if self.complex and deps.array_api_enabled:
            x = ncp.astype(x, ncp.result_type(self.A, x), copy=False)
        y = self.A @ x
        return ncp.reshape(y, (-1,)) if self.reshape else y

    def _rmatvec(self, x: NDArray) -> NDArray:
        ncp = get_array_module(x)
        if self.reshape:
            x = ncp.reshape(x, self.dimsdflatten)
        if self.complex:
            if deps.array_api_enabled:
                x = ncp.astype(x, ncp.result_type(self.A, x), copy=False)
            y = ncp.conj(self.A.T @ ncp.conj(x))
        else:
            y = self.A.T @ x
        return ncp.reshape(y, (-1,)) if self.reshape else y

    def inv(self) -> NDArray:
        r"""Return the inverse of :math:`\mathbf{A}`.

        Returns
        -------
        Ainv : :obj:`numpy.ndarray`
            Inverse matrix.

        """
        if sp.sparse.issparse(self.A):
            Ainv = inv(self.A)
        else:
            ncp = get_array_module(self.A)
            Ainv = ncp.linalg.inv(self.A)
        return Ainv
