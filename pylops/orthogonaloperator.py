__all__ = ["OrthogonalOperator"]

from typing import Any, cast

import numpy as np

from pylops.linearoperator import (
    LinearOperator,
    _AdjointLinearOperator,
    _ConjLinearOperator,
    _PowerLinearOperator,
    _ProductLinearOperator,
    _ScaledLinearOperator,
    _TransposedLinearOperator,
)
from pylops.utils.typing import NDArray, Tbackend, Torthogonality


class OrthogonalOperator(LinearOperator):
    r"""Orthogonal operator

    This class acts as a base class for all operators that can be orthogonal
    or semi-orthogonal (for at least one combination of input parameters).
    The kind of orthogonality is stored in the ``ortkind`` attribute:

    - ``"full"``: orthogonal (or unitary) operator, i.e.,
      ``Op.H * Op = I`` and ``Op * Op.H = I`` (square operators only);
    - ``"isometry"``: semi-orthogonal operator with orthonormal columns, i.e.,
      ``Op.H * Op = I`` (square or tall operators, e.g., tight frames);
    - ``"coisometry"``: semi-orthogonal operator with orthonormal rows, i.e.,
      ``Op * Op.H = I`` (square or wide operators, e.g., restriction);
    - ``None``: the operator is not orthogonal for the chosen input
      parameters, and all methods behave as in :class:`pylops.LinearOperator`.

    Subclasses whose orthogonality does not depend on their input parameters
    can set ``ortkind`` as a class attribute (``"full"`` by default),
    whilst subclasses whose orthogonality depends on their input parameters
    must set it as an instance attribute in their ``__init__`` method.

    A :class:`pylops.OrthogonalOperator` overrides methods in
    :class:`pylops.LinearOperator` to take advantage of the orthogonality
    property, namely:

    - ``lipschitz`` is always 1;
    - ``cond`` is 1 for ``"full"`` and ``"isometry"`` operators and
      :math:`\infty` for ``"coisometry"`` operators;
    - ``div`` (and the ``/`` operator) solves the linear problem
      :math:`\mathbf{y}=\mathbf{A}\mathbf{x}` by applying the adjoint
      operator, :math:`\mathbf{x}=\mathbf{A}^H\mathbf{y}`.

    Moreover, operators derived from an orthogonal operator that are
    themselves orthogonal remain instances of
    :class:`pylops.OrthogonalOperator`, namely its adjoint (``Op.H``) and
    transpose (``Op.T``), which swap ``"isometry"`` and ``"coisometry"``,
    its complex conjugate (``Op.conj()``), power (``Op ** p``), product with
    a scalar of unit modulus (e.g., ``-Op``), and product with another
    orthogonal operator (``Op * Op1``) provided that the two operators are
    not an ``"isometry"`` and a ``"coisometry"``. The same rule applies to
    :class:`pylops.Kronecker` and :class:`pylops.BlockDiag` of orthogonal
    operators.

    .. note:: End users of PyLops should not use this class directly but simply
          use operators that are already implemented. This class is meant for
          developers and it has to be used as the parent class of any new
          orthogonal operator developed within PyLops.

    Attributes
    ----------
    ortkind : :obj:`str` or :obj:`None`
        Orthogonality kind

    """

    ortkind: Torthogonality | None = "full"

    def __rmul__(self, x: float) -> LinearOperator:
        Op = super().__rmul__(x)
        if isinstance(Op, _ScaledLinearOperator) and np.abs(x) == 1:
            # scaling by a unit-modulus scalar preserves orthogonality
            return _orthogonal_like(
                Op, self.ortkind, _OrthogonalScaledLinearOperator, self, x
            )
        return Op

    def __pow__(self, p: int) -> LinearOperator:
        Op = super().__pow__(p)
        if isinstance(Op, _PowerLinearOperator):
            # power of an orthogonal operator is orthogonal
            return _orthogonal_like(
                Op, self.ortkind, _OrthogonalPowerLinearOperator, self, p
            )
        return Op

    def __neg__(self) -> LinearOperator:
        Op = super().__neg__()
        return _orthogonal_like(
            Op, self.ortkind, _OrthogonalScaledLinearOperator, self, -1
        )

    def _adjoint(self) -> LinearOperator:
        Op = super()._adjoint()
        return _orthogonal_like(
            Op,
            _adjoint_orthogonality(self.ortkind),
            _OrthogonalAdjointLinearOperator,
            self,
        )

    def _transpose(self) -> LinearOperator:
        Op = super()._transpose()
        return _orthogonal_like(
            Op,
            _adjoint_orthogonality(self.ortkind),
            _OrthogonalTransposedLinearOperator,
            self,
        )

    def dot(self, x: float | NDArray | LinearOperator) -> NDArray | LinearOperator:
        r"""Dot-product

        Dot-product between an orthogonal PyLops operator and a:

        - scalar: returns a scaled operator, i.e., ``alpha * Op``. If the
          scalar has unit modulus (:math:`|\alpha| = 1`), the scaled
          operator has the same orthogonality of ``Op`` and is returned as an
          instance of :class:`pylops.OrthogonalOperator`; otherwise a generic
          :class:`pylops.LinearOperator` is returned;
        - 1d- or nd-array: applies the operator to the input and returns
          an array (see :meth:`pylops.LinearOperator.dot` for details on the
          accepted shapes);
        - linear operator: returns the product of the two operators, i.e.,
          ``Op1 @ Op2``. If ``Op2`` is also an instance of
          :class:`pylops.OrthogonalOperator`, the product is orthogonal
          when both operators are ``"isometry"``
          (:math:`(\mathbf{A}\mathbf{B})^H\mathbf{A}\mathbf{B} =
          \mathbf{B}^H\mathbf{A}^H\mathbf{A}\mathbf{B} = \mathbf{I}`),
          both are ``"coisometry"``
          (:math:`\mathbf{A}\mathbf{B}(\mathbf{A}\mathbf{B})^H =
          \mathbf{A}\mathbf{B}\mathbf{B}^H\mathbf{A}^H = \mathbf{I}`), or at
          least one of them is ``"full"``, and is returned as an instance of
          :class:`pylops.OrthogonalOperator`; otherwise a generic
          :class:`pylops.LinearOperator` is returned.

        Parameters
        ----------
        x : :obj:`float`, :obj:`numpy.ndarray` or :obj:`pylops.LinearOperator`
            Input scalar, array (or matrix) or linear operator

        Returns
        -------
        y : :obj:`numpy.ndarray` or :obj:`pylops.LinearOperator`
            Scaled operator (scalar input), array (or matrix) that represents
            the result of applying the linear operator on ``x`` (array input),
            or product operator (operator input). Scaled and product
            operators are instances of :class:`pylops.OrthogonalOperator`
            when orthogonality is preserved.

        Raises
        ------
        ValueError
            If ``x`` is an array with an unsupported shape, or if the two
            operators have conflicting ``forceflat``.

        """
        Op = super().dot(x)
        if isinstance(Op, _ProductLinearOperator) and isinstance(x, OrthogonalOperator):
            # product of two orthogonal operators may be orthogonal
            return _orthogonal_like(
                Op,
                _product_orthogonality(self.ortkind, x.ortkind),
                _OrthogonalProductLinearOperator,
                self,
                x,
            )
        elif isinstance(Op, _ScaledLinearOperator) and np.abs(Op.args[1]) == 1:
            # scaling by a unit-modulus scalar preserves orthogonality
            alpha = cast(float, Op.args[1])
            return _orthogonal_like(
                Op, self.ortkind, _OrthogonalScaledLinearOperator, self, alpha
            )
        return Op

    def conj(self) -> LinearOperator:
        r"""Complex conjugate operator

        The complex conjugate of an orthogonal operator is itself orthogonal
        (e.g., :math:`(\mathbf{A}^*)^H\mathbf{A}^* = (\mathbf{A}^H\mathbf{A})^* =
        \mathbf{I}`), so the returned operator is an instance of
        :class:`pylops.OrthogonalOperator` with the same orthogonality and
        keeps all of its specialized methods (e.g., ``lipschitz`` and
        ``div``). The same holds for its adjoint, ``Op.conj().H``.

        Returns
        -------
        conjop : :obj:`pylops.LinearOperator`
            Complex conjugate operator

        """
        Op = super().conj()
        return _orthogonal_like(Op, self.ortkind, _OrthogonalConjLinearOperator, self)

    def div(
        self,
        y: float | NDArray,
        niter: int = 100,
        densesolver: str = "scipy",
    ) -> NDArray | LinearOperator:
        r"""Solve the linear problem or divide by a scalar

        Overloading of operator ``/`` to improve expressivity of `Pylops`
        when solving inverse problems.

        Division of an orthogonal PyLops operator by a:

        - scalar: returns a scaled operator, so ``Op / a`` is the same as
          ``Op * (1 / a)``.
        - 1d-array: solves the linear problem
          :math:`\mathbf{y}=\mathbf{A}\mathbf{x}` by applying the adjoint
          operator, :math:`\mathbf{x}=\mathbf{A}^H\mathbf{y}`. This is the
          exact solution for ``"full"`` operators, the least-squares solution
          for ``"isometry"`` operators (exact when :math:`\mathbf{y}` belongs
          to the range of the operator), and the minimum-norm solution for
          ``"coisometry"`` operators. When ``ortkind=None``, the
          problem is solved as in :meth:`pylops.LinearOperator.div`.

        Parameters
        ----------
        y : :obj:`float` or :obj:`numpy.ndarray`
            Scalar or data of size ``shape[0]``.
        niter : :obj:`int`, optional
            Number of iterations (used only when ``ortkind=None`` and
            ``explicit=False``)
        densesolver : :obj:`str`, optional
            Use scipy (``scipy``) or numpy (``numpy``) dense solver (used
            only when ``ortkind=None`` for square explicit operators
            with dense matrix)

        Returns
        -------
        xest : :obj:`pylops.LinearOperator` or :obj:`numpy.ndarray`
            Scaled operator or estimated model.

        """
        xest = self.__truediv__(y, niter=niter, densesolver=densesolver)
        return xest

    def __truediv__(
        self,
        y: NDArray | float,
        niter: int = 100,
        densesolver: str = "scipy",
    ) -> NDArray | LinearOperator:
        if np.isscalar(y) or self.ortkind is None:
            return super().__truediv__(y, niter=niter, densesolver=densesolver)
        return self.rmatvec(y)

    def lipschitz(
        self,
        square: bool = False,
        power_iter: bool = False,
        backend: str = "numpy",
        **kwargs_eig: dict[str, Any],
    ) -> float:
        r"""Lipschitz constant of linear operator.

        Return the Lipschitz constant of the linear operator, which for an
        orthogonal operator is always 1 (as well as its square). When
        ``ortkind=None``, the Lipschitz constant is estimated as in
        :meth:`pylops.LinearOperator.lipschitz`.

        Parameters
        ----------
        square : :obj:`bool`, optional
            Return the square of the Lipschitz constant (``True``) instead of
            the Lipschitz constant itself (``False``)
        power_iter : :obj:`bool`, optional
            Use power iteration to compute the largest eigenvalue of the
            normal operator (used only when ``ortkind=None``)
        backend : :obj:`str`, optional
            Backend used to estimate the Lipschitz constant (used only when
            ``ortkind=None``)
        **kwargs_eig
            Arbitrary keyword arguments for
            :meth:`pylops.LinearOperator.lipschitz` (used only when
            ``ortkind=None``)

        Returns
        -------
        lip : :obj:`float`
            Lipschitz constant (or its square if ``square=True``).

        """
        if self.ortkind is None:
            return super().lipschitz(
                square=square, power_iter=power_iter, backend=backend, **kwargs_eig
            )
        return 1.0

    def cond(
        self,
        uselobpcg: bool = False,
        backend: Tbackend = "numpy",
        **kwargs_eig: dict[str, Any],
    ) -> float:
        r"""Condition number of linear operator.

        Return the condition number of the linear operator, defined as the
        ratio of the largest and lowest eigenvalues (see
        :meth:`pylops.LinearOperator.cond`). This is 1 for ``"full"`` and
        ``"isometry"`` operators, whose eigenvalues of
        :math:`\mathbf{A}^H\mathbf{A}` are all equal to 1, and :math:`\infty`
        for ``"coisometry"`` operators with more columns than rows, whose
        normal operator :math:`\mathbf{A}^H\mathbf{A}` is a projection with
        some eigenvalues equal to 0. When ``ortkind=None``, the condition
        number is estimated as in :meth:`pylops.LinearOperator.cond`.

        Parameters
        ----------
        uselobpcg : :obj:`bool`, optional
            Use :func:`scipy.sparse.linalg.lobpcg` to compute eigenvalues
            (used only when ``ortkind=None``)
        backend : :obj:`str`, optional
            Backend to use (`numpy` or `cupy`) (used only when
            ``ortkind=None``)
        **kwargs_eig
            Arbitrary keyword arguments for :meth:`pylops.LinearOperator.cond`
            (used only when ``ortkind=None``)

        Returns
        -------
        cond : :obj:`float`
            Condition number.

        """
        if self.ortkind is None:
            return super().cond(uselobpcg=uselobpcg, backend=backend, **kwargs_eig)
        if self.ortkind == "coisometry" and self.shape[0] < self.shape[1]:
            return float(np.inf)
        return 1.0


def _adjoint_orthogonality(
    orthogonality: Torthogonality | None,
) -> Torthogonality | None:
    """Orthogonality of the adjoint (or transpose) of an operator

    The adjoint of an isometry is a coisometry and vice versa.

    """
    if orthogonality == "isometry":
        return "coisometry"
    if orthogonality == "coisometry":
        return "isometry"
    return orthogonality


def _product_orthogonality(
    orthogonality: Torthogonality | None,
    orthogonality1: Torthogonality | None,
) -> Torthogonality | None:
    """Orthogonality of the product of two operators

    The product of two operators with the same orthogonality has that
    orthogonality, and a ``"full"`` operator does not change the orthogonality
    of the other one. The product of an ``"isometry"`` and a ``"coisometry"``
    is not orthogonal (``None``). The same rules apply to Kronecker products,
    so this is also used to combine the axes of N-dimensional transforms.

    """
    if orthogonality is None or orthogonality1 is None:
        return None
    if orthogonality == "full":
        return orthogonality1
    if orthogonality1 == "full" or orthogonality == orthogonality1:
        return orthogonality
    return None


def _orthogonal_like(
    Op: LinearOperator,
    ortkind: Torthogonality | None,
    OrthOpClass: type[OrthogonalOperator],
    *args: Any,
) -> LinearOperator:
    """Turn a derived operator into its orthogonal counterpart

    Operators are first created by the methods of
    :class:`pylops.LinearOperator` (which take care of setting their
    attributes). If the derived operator is orthogonal (``ortkind``
    is not ``None``), an equivalent operator that also inherits from
    :class:`pylops.OrthogonalOperator` is created by passing ``args`` to
    ``OrthOpClass``, and the attributes of ``Op`` are copied onto it;
    otherwise, ``Op`` is returned as is.

    """
    if ortkind is None:
        return Op
    OpOrth = OrthOpClass(*args)
    Op._copy_attributes(OpOrth)
    OpOrth.ortkind = ortkind
    return OpOrth


class _OrthogonalScaledLinearOperator(_ScaledLinearOperator, OrthogonalOperator):
    """Orthogonal operator scaled by a unit-modulus scalar"""


class _OrthogonalConjLinearOperator(_ConjLinearOperator, OrthogonalOperator):
    """Complex conjugate of an orthogonal operator"""

    def _adjoint(self) -> LinearOperator:
        Op = _OrthogonalConjLinearOperator(self.Op.adjoint())
        Op.ortkind = _adjoint_orthogonality(self.ortkind)
        return Op


class _OrthogonalAdjointLinearOperator(_AdjointLinearOperator, OrthogonalOperator):
    """Adjoint of an orthogonal operator"""


class _OrthogonalTransposedLinearOperator(
    _TransposedLinearOperator, OrthogonalOperator
):
    """Transposition of an orthogonal operator"""


class _OrthogonalProductLinearOperator(_ProductLinearOperator, OrthogonalOperator):
    """Product of orthogonal operators"""


class _OrthogonalPowerLinearOperator(_PowerLinearOperator, OrthogonalOperator):
    """Power of an orthogonal operator"""
