__all__ = [
    "FirstDirectionalDerivative",
    "SecondDirectionalDerivative",
]


from pylops import LinearOperator
from pylops.basicoperators import Diagonal, Gradient, Sum
from pylops.utils.backend import array_namespace, xp_capabilities
from pylops.utils.typing import (
    ArrayProtocol,
    ArrayT,
    DTypeLike,
    InputDimsLike,
    Tderivkind,
)


@xp_capabilities()
class FirstDirectionalDerivative(LinearOperator):
    r"""First Directional derivative.

    Apply a directional derivative operator to a multi-dimensional array
    along either a single common axis or different axes for each
    point of the array.

    .. note:: At least 2 dimensions are required, consider using
      :py:func:`pylops.FirstDerivative` for 1d arrays.

    Parameters
    ----------
    dims : :obj:`tuple`
        Number of samples for each dimension.
    v : :obj:`numpy.ndarray`, optional
        Single direction (array of size :math:`n_\text{dims}`) or group of directions
        (array of size :math:`[n_\text{dims} \times n_{d_0} \times ... \times n_{d_{n_\text{dims}}}]`)
    sampling : :obj:`tuple` or :obj:`float`, optional
        Sampling steps for each direction. If a single float
        is provided, it is used for all directions.
    edge : :obj:`bool`, optional
        Use reduced order derivative at edges (``True``) or
        ignore them (``False``).
    kind : :obj:`str`, optional
        Derivative kind (``forward``, ``centered``, or ``backward``).
    dtype : :obj:`str`, optional
        Type of elements in input array.

    Attributes
    ----------
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.

    Notes
    -----
    The FirstDirectionalDerivative applies a first-order derivative
    to a multi-dimensional array along the direction defined by the unitary
    vector :math:`\mathbf{v}`:

    .. math::
        df_\mathbf{v} =
            \nabla f \mathbf{v}

    or along the directions defined by the unitary vectors
    :math:`\mathbf{v}(x, y)`:

    .. math::
        df_\mathbf{v}(x,y) =
            \nabla f(x,y) \mathbf{v}(x,y)

    where we have here considered the 2-dimensional case.

    This operator can be easily implemented as the concatenation of the
    :py:class:`pylops.Gradient` operator and the :py:class:`pylops.Diagonal`
    operator with :math:`\mathbf{v}` along the main diagonal.

    """

    def __init__(
        self,
        dims: InputDimsLike,
        v: ArrayProtocol,
        sampling: float | InputDimsLike = 1.0,
        edge: bool = False,
        kind: Tderivkind = "centered",
        dtype: DTypeLike = "float64",
        name: str = "F",
    ):
        self.sampling = sampling
        self.edge = edge
        self.kind = kind
        self.v = v
        Op = self._calc_first_ddop(
            dims=dims,
            v=v,
            sampling=sampling,
            edge=edge,
            kind=kind,
            dtype=dtype,
        )
        super().__init__(Op=Op, name=name)

    def _matvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = super()._matvec(x)
        return res

    def _rmatvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = super()._rmatvec(x)
        return res

    @staticmethod
    def _calc_first_ddop(
        dims: InputDimsLike,
        v: ArrayProtocol,
        sampling: float | InputDimsLike,
        edge: bool,
        kind: Tderivkind,
        dtype: DTypeLike,
    ) -> LinearOperator:
        Gop = Gradient(dims, sampling=sampling, edge=edge, kind=kind, dtype=dtype)
        dims_t = tuple(int(d) for d in dims)
        gdims = (len(dims_t), *dims_t)
        if v.ndim == 1:
            Dop = Diagonal(v, dims=gdims, axis=0, dtype=dtype)
        else:
            Dop = Diagonal(array_namespace(v).reshape(v, (-1,)), dtype=dtype)
        Sop = Sum(dims=gdims, axis=0, dtype=dtype)
        return Sop * Dop * Gop


@xp_capabilities()
class SecondDirectionalDerivative(LinearOperator):
    r"""Second Directional derivative.

    Apply a second directional derivative operator to a multi-dimensional array
    along either a single common axis or different axes for each
    point of the array.

    .. note:: At least 2 dimensions are required, consider using
      :py:func:`pylops.SecondDerivative` for 1d arrays.

    Parameters
    ----------
    dims : :obj:`tuple`
        Number of samples for each dimension.
    v : :obj:`numpy.ndarray`, optional
        Single direction (array of size :math:`n_\text{dims}`) or group of directions
        (array of size :math:`[n_\text{dims} \times n_{d_0} \times ... \times n_{d_{n_\text{dims}}}]`)
    sampling : :obj:`tuple` or :obj:`float`, optional
        Sampling steps for each direction. If a single float
        is provided, it is used for all directions.
    edge : :obj:`bool`, optional
        Use reduced order derivative at edges (``True``) or
        ignore them (``False``).
    kind : :obj:`str`, optional
        .. versionadded:: 2.7.0

        Derivative kind (``forward``, ``centered``, or ``backward``).
    dtype : :obj:`str`, optional
        Type of elements in input array.

    Attributes
    ----------
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.

    Notes
    -----
    The SecondDirectionalDerivative applies a second-order derivative
    to a multi-dimensional array along the direction defined by the unitary
    vector :math:`\mathbf{v}`:

    .. math::
        d^2f_\mathbf{v} =
            - D_\mathbf{v}^T [D_\mathbf{v} f]

    where :math:`D_\mathbf{v}` is the first-order directional derivative
    implemented by :func:`pylops.SecondDirectionalDerivative`.

    This operator is sometimes also referred to as directional Laplacian
    in the literature.
    """

    def __init__(
        self,
        dims: InputDimsLike,
        v: ArrayProtocol,
        sampling: float | InputDimsLike = 1.0,
        edge: bool = False,
        kind: Tderivkind = "centered",
        dtype: DTypeLike = "float64",
        name: str = "S",
    ):
        self.sampling = sampling
        self.edge = edge
        self.kind = kind
        self.v = v
        Op = self._calc_second_ddop(
            dims=dims, v=v, sampling=sampling, edge=edge, kind=kind, dtype=dtype
        )
        super().__init__(Op=Op, name=name)

    def _matvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = super()._matvec(x)
        return res

    def _rmatvec(self, x: ArrayT) -> ArrayT:
        res: ArrayT = super()._rmatvec(x)
        return res

    @staticmethod
    def _calc_second_ddop(
        dims: InputDimsLike,
        v: ArrayProtocol,
        sampling: float | InputDimsLike,
        edge: bool,
        kind: Tderivkind,
        dtype: DTypeLike,
    ) -> LinearOperator:
        Dop = FirstDirectionalDerivative(
            dims=dims, v=v, sampling=sampling, edge=edge, kind=kind, dtype=dtype
        )
        return -Dop.H * Dop
