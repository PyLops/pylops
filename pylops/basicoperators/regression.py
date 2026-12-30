__all__ = ["Regression"]

import numpy as np
from array_api_compat import is_array_api_obj

from pylops import LinearOperator
from pylops.utils.backend import array_namespace, xp_capabilities
from pylops.utils.typing import ArrayProtocol, DTypeLike


@xp_capabilities()
class Regression(LinearOperator):
    r"""Polynomial regression.

    Creates an operator that applies polynomial regression to a set of points.
    Values along the :math:`t`-axis must be provided while initializing the operator.
    The coefficients of the polynomial regression form the model vector to
    be provided in forward mode, while the values of the regression
    curve shall be provided in adjoint mode.

    Parameters
    ----------
    taxis : :obj:`numpy.ndarray`
        Elements along the :math:`t`-axis.
    order : :obj:`int`
        Order of the regressed polynomial.
    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    TypeError
        If ``taxis`` is not :obj:`numpy.ndarray`.

    See Also
    --------
    LinearRegression: Linear regression

    Notes
    -----
    The Regression operator solves the following problem:

    .. math::
        y_i = \sum_{n=0}^\text{order} x_n t_i^n  \qquad \forall i=0,1,\ldots,N-1

    where :math:`N` represents the number of points in ``taxis``. We can
    express this problem in a matrix form

    .. math::
        \mathbf{y}=  \mathbf{A} \mathbf{x}

    where

    .. math::
        \mathbf{y}= [y_0, y_1,\ldots,y_{N-1}]^T,
        \qquad \mathbf{x}= [x_0, x_1,\ldots,x_\text{order}]^T

    and

    .. math::
        \mathbf{A}
        = \begin{bmatrix}
            1      & t_{0}  & t_{0}^2 & \ldots & t_{0}^\text{order}  \\
            1      & t_{1}  & t_{1}^2 & \ldots & t_{1}^\text{order}  \\
            \vdots & \vdots & \vdots  & \ddots & \vdots             \\
            1      & t_{N-1}  & t_{N-1}^2 & \ldots & t_{N-1}^\text{order}
        \end{bmatrix}_{N\times \text{order}+1}

    """

    def __init__(
        self,
        taxis: ArrayProtocol,
        order: int,
        dtype: DTypeLike = "float64",
        name: str = "R",
    ) -> None:
        raw_taxis = taxis
        if not is_array_api_obj(taxis):
            msg = "t must be ndarray..."
            raise TypeError(msg)
        self.taxis = raw_taxis
        self.order = order
        shape = (raw_taxis.shape[0] or 0, self.order + 1)
        super().__init__(dtype=np.dtype(dtype), shape=shape, name=name)

    def _matvec(self, x: ArrayProtocol) -> ArrayProtocol:
        return self.apply(self.taxis, x)

    def _rmatvec(self, x: ArrayProtocol) -> ArrayProtocol:
        xp = array_namespace(x)
        return xp.stack(
            [xp.sum((self.taxis**i) * x) for i in range(self.order + 1)]  # type: ignore[operator]
        )

    def apply(self, t: ArrayProtocol, x: ArrayProtocol) -> ArrayProtocol:
        """Return values along y-axis given certain ``t`` location(s) along
        t-axis and regression coefficients ``x``

        Parameters
        ----------
        t : :obj:`numpy.ndarray`
            Elements along the t-axis.
        x : :obj:`numpy.ndarray`
            Regression coefficients

        Returns
        -------
        y : :obj:`numpy.ndarray`
            Values along y-axis

        """
        xp = array_namespace(t, x)
        y = xp.zeros_like(t)
        for i in range(self.order + 1):
            y = y + x[i] * t**i  # type: ignore[index, operator]
        return y
