__all__ = ["MemoizeOperator"]


from pylops import LinearOperator
from pylops.utils.backend import array_copy, array_namespace, xp_capabilities
from pylops.utils.typing import ArrayProtocol


@xp_capabilities(
    jax_jit=False,
    reason="uses Python cache state and data-dependent equality checks",
)
class MemoizeOperator(LinearOperator):
    r"""Memoize Operator.

    This operator can be used to wrap any PyLops operator and add a memoize
    functionality - i.e., store the last ``max_neval`` model/data
    vector pairs for forward and adjoint evaluations. Note that cache
    hits require identical input values and dtype; nearby vectors are
    evaluated independently.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        PyLops linear operator
    max_neval : :obj:`int`, optional
        Maximum number of previous evaluations stored,
        use ``np.inf`` for infinite memory

    Attributes
    ----------
    store : :obj:`list`
        List of stored (x, y) pairs.
    neval : :obj:`int`
        Number of evaluations of the operator.
    shape : :obj:`tuple`
        Operator shape. :math:`[n \times m]`.

    """

    def __init__(
        self,
        Op: LinearOperator,
        max_neval: int = 10,
    ) -> None:
        super().__init__(Op=Op)

        self.max_neval = max_neval
        self.store: list[tuple[ArrayProtocol, ArrayProtocol]] = []  # Store (x, y)
        self._store_is_adjoint: list[bool] = []
        self.neval = 0  # Number of evaluations of the operator

    def _matvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        for (xstored, ystored), is_adjoint in zip(
            self.store, self._store_is_adjoint, strict=True
        ):
            if (
                not is_adjoint
                and xstored.dtype == x.dtype
                and bool(xp.all(xstored == x))
            ):
                return ystored
        if len(self.store) + 1 > self.max_neval:
            del self.store[0]  # Delete oldest
            del self._store_is_adjoint[0]
        y: ArrayProtocol = self.Op._matvec(x)
        self.neval += 1
        self.store.append((array_copy(x), array_copy(y)))
        self._store_is_adjoint.append(False)
        return y

    def _rmatvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        for (xstored, ystored), is_adjoint in zip(
            self.store, self._store_is_adjoint, strict=True
        ):
            if is_adjoint and ystored.dtype == x.dtype and bool(xp.all(ystored == x)):
                return xstored
        if len(self.store) + 1 > self.max_neval:
            del self.store[0]  # Delete oldest
            del self._store_is_adjoint[0]
        res: ArrayProtocol = self.Op._rmatvec(x)
        self.neval += 1
        self.store.append((array_copy(res), array_copy(x)))
        self._store_is_adjoint.append(True)
        return res
