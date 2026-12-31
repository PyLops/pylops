__all__ = [
    "IRLS",
    "OMP",
    "ISTA",
    "FISTA",
    "SPGL1",
    "SplitBregman",
]

import logging
import time
from collections.abc import Callable, Sequence
from math import sqrt
from typing import Any, Optional

import numpy as np
from array_api_compat import device as _array_device
from array_api_compat import is_numpy_namespace
from scipy.sparse.linalg import lsqr

from pylops import LinearOperator
from pylops.basicoperators import Diagonal, Identity, VStack
from pylops.optimization.basesolver import Solver, _units
from pylops.optimization.basic import cgls
from pylops.optimization.callback import _callback_stop
from pylops.optimization.eigs import power_iteration
from pylops.optimization.leastsquares import regularized_inversion
from pylops.utils import deps
from pylops.utils.backend import (
    array_concat,
    array_copy,
    array_namespace,
    array_vector_norm,
    array_zeros,
    get_array_module,
    get_module_name,
    get_real_dtype,
    inplace_set,
    supports_preallocate,
    xp_capabilities,
)
from pylops.utils.typing import (
    InputDimsLike,
    NDArray,
    SamplingLike,
    Tirlskind,
    Tmemunit,
    Tsolverengine,
    Tthreshkind,
)

spgl1_message = deps.spgl1_import("the spgl1 solver")

if spgl1_message is None:
    from spgl1 import spgl1 as ext_spgl1

logger = logging.getLogger(__name__)


def _hardthreshold(x: NDArray, thresh: float) -> NDArray:
    r"""Hard thresholding.

    Applies hard thresholding to vector ``x`` (equal to the proximity
    operator for :math:`\|\mathbf{x}\|_0`) as shown in [1]_.

    .. [1] Chen, F., Shen, L., Suter, B.W., “Computing the proximity
       operator of the ℓp norm with 0 < p < 1”,
       IET Signal Processing, vol. 10. 2016.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    thresh : :obj:`float`
        Threshold

    Returns
    -------
    x1 : :obj:`numpy.ndarray`
        Thresholded vector

    """
    xp = array_namespace(x)
    return xp.where(xp.abs(x) <= sqrt(2 * thresh), xp.zeros_like(x), x)


def _softthreshold(x: NDArray, thresh: float | NDArray) -> NDArray:
    r"""Soft thresholding.

    Applies soft thresholding to vector ``x`` (equal to the proximity
    operator for :math:`\|\mathbf{x}\|_1`) as shown in [1]_.

    .. [1] Chen, F., Shen, L., Suter, B.W., “Computing the proximity
       operator of the ℓp norm with 0 < p < 1”,
       IET Signal Processing, vol. 10. 2016.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    thresh : :obj:`float`
        Threshold

    Returns
    -------
    x1 : :obj:`numpy.ndarray`
        Thresholded vector

    """
    xp = array_namespace(x)
    if xp.isdtype(x.dtype, "complex floating"):
        # https://stats.stackexchange.com/questions/357339/soft-thresholding-
        # for-the-lasso-with-complex-valued-data
        phase = xp.atan2(xp.imag(x), xp.real(x))
        x1 = xp.maximum(xp.abs(x) - thresh, 0.0) * xp.exp(1j * phase)
    else:
        x1 = xp.maximum(xp.abs(x) - thresh, 0.0) * xp.sign(x)
    return x1


def _halfthreshold(x: NDArray, thresh: float) -> NDArray:
    r"""Half thresholding.

    Applies half thresholding to vector ``x`` (equal to the proximity
    operator for :math:`\|\mathbf{x}\|_{1/2}^{1/2}`) as shown in [1]_.

    .. [1] Chen, F., Shen, L., Suter, B.W., “Computing the proximity
       operator of the ℓp norm with 0 < p < 1”,
       IET Signal Processing, vol. 10. 2016.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    thresh : :obj:`float`
        Threshold

    Returns
    -------
    x1 : :obj:`numpy.ndarray`
        Thresholded vector

        .. warning::
            Since version 1.17.0 does not produce ``np.nan`` on bad input.

    """
    xp = array_namespace(x)
    nonzero = x != 0
    safe_x = xp.where(nonzero, x, xp.ones_like(x))
    arg = xp.where(
        nonzero,
        (thresh / 8.0) * (xp.abs(safe_x) / 3.0) ** (-1.5),
        xp.ones_like(x),
    )
    if xp.isdtype(arg.dtype, "complex floating"):
        arg = xp.clip(xp.real(arg), -1.0, 1.0) + 1j * xp.clip(xp.imag(arg), -1.0, 1.0)
    else:
        arg = xp.clip(arg, -1.0, 1.0)
    phi = 2.0 / 3.0 * xp.acos(arg)
    x1 = 2.0 / 3.0 * x * (1.0 + xp.cos(2.0 * np.pi / 3.0 - phi))
    return xp.where(
        xp.abs(x) <= (54.0 ** (1.0 / 3.0) / 4.0) * thresh ** (2.0 / 3.0),
        xp.zeros_like(x1),
        x1,
    )


def _hardthreshold_percentile(x: NDArray, perc: float) -> NDArray:
    r"""Percentile Hard thresholding.

    Applies hard thresholding to vector ``x`` using a percentile to define
    the amount of values in the input vector to be preserved as shown in [1]_.

    .. [1] Chen, Y., Chen, K., Shi, P., Wang, Y., “Irregular seismic
       data reconstruction using a percentile-half-thresholding algorithm”,
       Journal of Geophysics and Engineering, vol. 11. 2014.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    thresh : :obj:`float`
        Threshold

    Returns
    -------
    x1 : :obj:`numpy.ndarray`
        Thresholded vector

    """
    thresh = np.percentile(np.abs(x), perc)
    return _hardthreshold(x, 0.5 * thresh**2)


def _softthreshold_percentile(x: NDArray, perc: float) -> NDArray:
    r"""Percentile Soft thresholding.

    Applies soft thresholding to vector ``x`` using a percentile to define
    the amount of values in the input vector to be preserved as shown in [1]_.

    .. [1] Chen, Y., Chen, K., Shi, P., Wang, Y., “Irregular seismic
       data reconstruction using a percentile-half-thresholding algorithm”,
       Journal of Geophysics and Engineering, vol. 11. 2014.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    perc : :obj:`float`
        Percentile

    Returns
    -------
    x : :obj:`numpy.ndarray`
        Thresholded vector

    """
    thresh = np.percentile(np.abs(x), perc)
    return _softthreshold(x, thresh)


def _halfthreshold_percentile(x: NDArray, perc: float) -> NDArray:
    r"""Percentile Half thresholding.

    Applies half thresholding to vector ``x`` using a percentile to define
    the amount of values in the input vector to be preserved as shown in [1]_.

    .. [1] Xu, Z., Xiangyu, C., Xu, F. and Zhang, H., “L1/2 Regularization: A
       Thresholding Representation Theory and a Fast Solver”, IEEE Transactions
       on Neural Networks and Learning Systems, vol. 23. 2012.

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Vector
    perc : :obj:`float`
        Percentile

    Returns
    -------
    x : :obj:`numpy.ndarray`
        Thresholded vector

    """
    thresh = np.percentile(np.abs(x), perc)
    # return _halfthreshold(x, (2. / 3. * thresh) ** (1.5))
    return _halfthreshold(x, (4.0 / 54 ** (1.0 / 3.0) * thresh) ** 1.5)


@xp_capabilities(
    jax_jit=False,
    allow_dask_compute=False,
    reason="eager Python control flow; routes non-numpy backends through PyLops CGLS/CG",
)
class IRLS(Solver):
    r"""Iteratively reweighted least squares.

    Solve an optimization problem with :math:`L_1` cost function (data IRLS)
    or :math:`L_1` regularization term (model IRLS) given the operator ``Op``
    and data ``y``.

    In the *data IRLS*, the cost function is minimized by iteratively solving a
    weighted least squares problem with the weight at iteration :math:`i`
    being based on the data residual at iteration :math:`i-1`. This IRLS solver
    is robust to *outliers* since the L1 norm given less weight to large
    residuals than L2 norm does.

    Similarly in the *model IRLS*, the weight at at iteration :math:`i`
    is based on the model at iteration :math:`i-1`. This IRLS solver inverts
    for a sparse model vector.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.
    can_preallocate : :obj:`bool`
        Whether the input data supports in-place preallocation (``False`` for
        JAX arrays or when ``PYLOPS_ARRAY_API=1``).
    r : :obj:`numpy.ndarray`
        Residual vector of size :math:`[N \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called.
    rw : :obj:`numpy.ndarray`
        Weighting vector of size :math:`[N \times 1]` for ``kind=data``
        or ``kind=datamodel`` or of size :math:`[M \times 1]` for ``kind=model``
        used in the solver when ``preallocate=True``. Available only
        after ``setup`` is called and updated at each call to ``step``.
    cost : :obj:`list`
        History of the L2 norm of the residual. Available only after
        ``setup`` is called and updated at each call to ``step``.
    iiter : :obj:`int`
        Current iteration number. Available only after
        ``setup`` is called and updated at each call to ``step``.

    Raises
    ------
    NotImplementedError
        If ``kind`` is different from model or data

    Notes
    -----
    *Data IRLS* solves the following optimization problem for the operator
    :math:`\mathbf{Op}` and the data :math:`\mathbf{y}`:

    .. math::
        J = \|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_1

    by a set of outer iterations which require to repeatedly solve a
    weighted least squares problem of the form:

    .. math::
        \DeclareMathOperator*{\argmin}{arg\,min}
        \mathbf{x}^{(i+1)} = \argmin_\mathbf{x} \|\mathbf{y} -
        \mathbf{Op}\,\mathbf{x}\|_{2, \mathbf{R}^{(i)}}^2 +
        \epsilon_\mathbf{I}^2 \|\mathbf{x}\|_2^2

    where :math:`\mathbf{R}^{(i)}` is a diagonal weight matrix
    whose diagonal elements at iteration :math:`i` are equal to the absolute
    inverses of the residual vector :math:`\mathbf{r}^{(i)} =
    \mathbf{y} - \mathbf{Op}\,\mathbf{x}^{(i)}` at iteration :math:`i`.
    More specifically the :math:`j`-th element of the diagonal of
    :math:`\mathbf{R}^{(i)}` is

    .. math::
        R^{(i)}_{j,j} = \frac{1}{\left| r^{(i)}_j \right| + \epsilon_\mathbf{R}}

    or

    .. math::
        R^{(i)}_{j,j} = \frac{1}{\max\{\left|r^{(i)}_j\right|, \epsilon_\mathbf{R}\}}

    depending on the choice ``threshR``. In either case,
    :math:`\epsilon_\mathbf{R}` is the user-defined stabilization/thresholding
    factor [1]_.

    Similarly *model IRLS* solves the following optimization problem for the
    operator :math:`\mathbf{Op}` and the data :math:`\mathbf{y}`:

    .. math::
        J = \|\mathbf{x}\|_1 \quad \text{subject to} \quad
        \mathbf{y} = \mathbf{Op}\,\mathbf{x}

    by a set of outer iterations which require to repeatedly solve a
    weighted least squares problem of the form [2]_:

    .. math::
        \mathbf{x}^{(i+1)} = \operatorname*{arg\,min}_\mathbf{x}
        \|\mathbf{x}\|_{2, \mathbf{R}^{(i)}}^2 \quad \text{subject to} \quad
        \mathbf{y} = \mathbf{Op}\,\mathbf{x}

    where :math:`\mathbf{R}^{(i)}` is a diagonal weight matrix
    whose diagonal elements at iteration :math:`i` are equal to the absolutes
    of the model vector :math:`\mathbf{x}^{(i)}` at iteration
    :math:`i`. More specifically the :math:`j`-th element of the diagonal of
    :math:`\mathbf{R}^{(i)}` is

    .. math::
        R^{(i)}_{j,j} = \left|x^{(i)}_j\right|.

    .. [1] https://en.wikipedia.org/wiki/Iteratively_reweighted_least_squares
    .. [2] Chartrand, R., and Yin, W. "Iteratively reweighted algorithms for
       compressive sensing", IEEE. 2008.

    """

    def _print_setup(self, xcomplex: bool = False) -> None:
        self._print_solver(f" ({self.kind})")

        strpar = f"threshR = {self.threshR}\tepsR = {self.epsR}\tepsI = {self.epsI}"
        if self.nouter is not None:
            strpar1 = f"tol = {self.tolIRLS}\tnouter = {self.nouter}"
        else:
            strpar1 = f"tol = {self.tolIRLS}"
        print(strpar)
        print(strpar1)
        print("-" * 80)
        if not xcomplex:
            head1 = "    Itn           x[0]              r2norm"
        else:
            head1 = "    Itn              x[0]                  r2norm"
        print(head1)

    def _print_step(self, x: NDArray) -> None:
        is_c = array_namespace(x).isdtype(x.dtype, "complex floating")
        strx = f"{complex(x[0]):1.2e}   " if is_c else f"{float(x[0]):11.4e}"
        str1 = f"{self.iiter:6g}        " + strx
        str2 = f"         {float(self.rnorm):10.3e}"
        print(str1 + str2)

    def memory_usage(
        self,
        kind: Tirlskind = "data",
        show: bool = False,
        unit: Tmemunit = "B",
    ) -> float:
        """Compute memory usage of the solver

        .. note:: The memory usage is computed assuming that
        ``engine="pylops"`` is used. When ``engine="scipy"`` is
        used instead, :func:`scipy.sparse.linalg.lsqr` may consume
        more memory.

        Parameters
        ----------
        kind : :obj:`str`, optional
            Kind of solver (``model``, ``data`` or ``datamodel``)
        show : :obj:`bool`, optional
            Display memory usage
        unit: :obj:`str`, optional
            Unit used to display memory usage (
            ``B``, ``KB``, ``MB`` or ``GB``)

        Returns
        -------
        memuse : :obj:`float`
            Memory usage in bytes

        """
        # Get number of bytes of dtype used in the solver
        nbytes = np.dtype(self.Op.dtype).itemsize

        # Setup: y + augmented y if kind=datamodel
        memuse = self.Op.shape[0] * nbytes
        if kind == "datamodel":
            memuse += self.Op.shape[1] * nbytes

        # Step (additional variables to those in setup): r, rw
        # and inner solver (CGLS)
        if kind == "data":
            memuse += 2 * self.Op.shape[0] * nbytes
            # inner solver (regularized_inversion works
            # on its own copy of y)
            memuse += (5 * self.Op.shape[1] + 3 * self.Op.shape[0]) * nbytes
        elif kind == "model":
            memuse += (self.Op.shape[0] + self.Op.shape[1]) * nbytes
            # inner solver on [N x N] system (y is shared with the solver)
            memuse += 7 * self.Op.shape[0] * nbytes
        elif kind == "datamodel":
            nd = self.Op.shape[0] + self.Op.shape[1]
            memuse += 2 * nd * nbytes
            # inner solver on [(N+M) x M] system (regularized_inversion
            # works on its own copy of y)
            memuse += (5 * self.Op.shape[1] + 3 * nd) * nbytes

        if show:
            print(f"IRLS predicted memory usage: {memuse / _units[unit]:.2f} {unit}")

        return memuse

    def setup(
        self,
        y: NDArray,
        nouter: int | None = None,
        threshR: bool = False,
        epsR: float = 1e-10,
        epsI: float = 1e-10,
        tolIRLS: float = 1e-10,
        warm: bool = False,
        kind: Tirlskind = "data",
        preallocate: bool = False,
        show: bool = False,
    ) -> None:
        r"""Setup solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        nouter : :obj:`int`, optional
            Number of outer iterations
        threshR : :obj:`bool`, optional
            Apply thresholding in creation of weight (``True``)
            or damping (``False``)
        epsR : :obj:`float`, optional
            Damping to be applied to residuals for weighting term
        epsI : :obj:`float`, optional
            Tikhonov damping
        tolIRLS : :obj:`float`, optional
            Tolerance. Stop outer iterations if difference between inverted model
            at subsequent iterations is smaller than ``tolIRLS``
        warm  : :obj:`bool`, optional
            Warm start each inversion inner step with previous estimate (``True``)
            or not (``False``). This only applies to ``kind="data"`` and
            ``kind="datamodel"``
        kind : :obj:`str`, optional
            Kind of solver (``model``, ``data`` or ``datamodel``)
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display setup log

        """
        self.y = y
        self.nouter = nouter
        self.threshR = threshR
        self.epsR = epsR
        self.epsI = epsI
        self.tolIRLS = tolIRLS
        self.warm = warm
        self.kind = kind

        self.ncp = get_array_module(y)
        self.can_preallocate = supports_preallocate(y)
        self._setpreallocate(preallocate)

        # choose step to use
        if self.kind == "data":
            self._step = self._step_data
        elif self.kind == "model":
            self._step = self._step_model
            self.Iop = Identity(int(self.Op.shape[0]), dtype=self.Op.dtype)
        elif self.kind == "datamodel":
            self._step = self._step_data
            # augment Op and y
            self.Op = VStack([self.Op, epsI * Identity(self.Op.shape[1])])
            self.epsI = 0.0  # as epsI is added to the augmented system already
            self.y = array_concat([self.y, array_zeros(self.y, int(self.Op.shape[1]))])
        else:
            msg = f"`kind` must be model, data or datamodel, got {kind}"
            raise NotImplementedError(msg)

        if self.preallocate:
            self.r = self.ncp.empty_like(self.y)
            if "data" in self.kind:
                self.rw = self.ncp.empty_like(self.y)
            else:
                self.rw = self.ncp.empty(self.Op.shape[1], dtype=self.Op.dtype)

        # create variables to track the residual norm and iterations
        self.cost = [
            float(array_vector_norm(self.y)),
        ]
        self.iiter = 0

        # print setup
        if show:
            self._print_setup()

    def _step_data(
        self, x: NDArray, engine: Tsolverengine = "scipy", **kwargs_solver
    ) -> NDArray:
        r"""Run one step of solver with L1 data term"""
        # add preallocate to keywords of solver
        if self.preallocate and (
            engine == "pylops" or not is_numpy_namespace(self.ncp)
        ):
            kwargs_solver["preallocate"] = True
        if self.iiter == 0:
            # first iteration (standard least-squares)
            x = regularized_inversion(
                self.Op,
                self.y,
                None,
                x0=x if self.warm else None,
                damp=self.epsI,
                engine=engine,
                **kwargs_solver,
            )[0]
        else:
            # other iterations (weighted least-squares)
            if self.preallocate and self.iiter == 1:
                self.rw = self.ncp.zeros_like(self.y)

            if not self.preallocate:
                if self.threshR:
                    self.rw = 1.0 / self.ncp.maximum(self.ncp.abs(self.r), self.epsR)
                else:
                    self.rw = 1.0 / (self.ncp.abs(self.r) + self.epsR)
                self.rw = self.rw / self.ncp.max(self.rw)
            else:
                if self.threshR:
                    self.ncp.divide(
                        1.0,
                        self.ncp.maximum(self.ncp.abs(self.r), self.epsR),
                        out=self.rw,
                    )
                else:
                    self.ncp.divide(
                        1.0, (self.ncp.abs(self.r) + self.epsR), out=self.rw
                    )
                self.ncp.divide(self.rw, self.ncp.max(self.rw), out=self.rw)

            R = Diagonal(self.ncp.sqrt(self.rw))
            x = regularized_inversion(
                self.Op,
                self.y,
                None,
                Weight=R,
                x0=x if self.warm else None,
                damp=self.epsI,
                engine=engine,
                **kwargs_solver,
            )[0]
        return x

    def _step_model(
        self, x: NDArray, engine: Tsolverengine = "scipy", **kwargs_solver
    ) -> NDArray:
        r"""Run one step of solver with L1 model term"""
        # add preallocate to keywords of solver
        if self.preallocate and (
            engine == "pylops" or not is_numpy_namespace(self.ncp)
        ):
            kwargs_solver["preallocate"] = True
        if self.iiter == 0:
            # first iteration (unweighted least-squares)
            if engine == "scipy" and is_numpy_namespace(self.ncp):
                x = self.Op.rmatvec(
                    lsqr(
                        self.Op @ self.Op.H + (self.epsI**2) * self.Iop,
                        self.y,
                        **kwargs_solver,
                    )[0]
                )
            elif engine == "pylops" or not is_numpy_namespace(self.ncp):
                x = self.Op.rmatvec(
                    cgls(
                        self.Op @ self.Op.H + (self.epsI**2) * self.Iop,
                        self.y,
                        array_zeros(self.y, int(self.Op.shape[0]), dtype=self.Op.dtype),
                        **kwargs_solver,
                    )[0]
                )
        else:
            # other iterations (weighted least-squares)
            if self.preallocate and self.iiter == 1:
                self.rw = self.ncp.zeros_like(x)
            if not self.preallocate:
                self.rw = self.ncp.abs(x)
                self.rw = self.rw / self.ncp.max(self.rw)
            else:
                self.ncp.abs(x, out=self.rw)
                self.ncp.divide(self.rw, self.ncp.max(self.rw), out=self.rw)

            R = Diagonal(
                self.rw,
                dtype=self.Op.dtype if deps.array_api_enabled else self.rw.dtype,
            )
            if engine == "scipy" and is_numpy_namespace(self.ncp):
                x = R.matvec(
                    self.Op.rmatvec(
                        lsqr(
                            self.Op @ R @ self.Op.H + self.epsI**2 * self.Iop,
                            self.y,
                            **kwargs_solver,
                        )[0]
                    )
                )
            elif engine == "pylops" or not is_numpy_namespace(self.ncp):
                x = R.matvec(
                    self.Op.rmatvec(
                        cgls(
                            self.Op @ R @ self.Op.H + self.epsI**2 * self.Iop,
                            self.y,
                            array_zeros(
                                self.y, int(self.Op.shape[0]), dtype=self.Op.dtype
                            ),
                            **kwargs_solver,
                        )[0]
                    )
                )
        return x

    def step(
        self,
        x: NDArray,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        **kwargs_solver,
    ) -> NDArray:
        r"""Run one step of solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by a step of ISTA
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        show : :obj:`bool`, optional
            Display iteration log
        **kwargs_solver
            Arbitrary keyword arguments for
            :py:func:`scipy.sparse.linalg.cg` solver for data IRLS and
            :py:func:`scipy.sparse.linalg.lsqr` solver for model IRLS when using
            numpy data and ``engine='scipy'`` (or
            :py:func:`pylops.optimization.solver.cg` and
            :py:func:`pylops.optimization.solver.cgls` when using cupy data or
            ``engine='pylops'``)

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Updated model vector

        """
        # update model
        x = self._step(x, engine=engine, **kwargs_solver)

        # compute residual
        if not self.preallocate:
            self.r: NDArray = self.y - self.Op.matvec(x)
        else:
            self.ncp.subtract(self.y, self.Op.matvec(x), out=self.r)
        self.rnorm = array_vector_norm(self.r)

        self.iiter += 1
        self.cost.append(float(self.rnorm))
        if show:
            self._print_step(x)
        return x

    def run(
        self,
        x: NDArray | None,
        nouter: int = 10,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
        **kwargs_solver,
    ) -> NDArray:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of IRLS. Provide
            ``None`` to initialize internally as zero vector
        nouter : :obj:`int`, optional
            Number of outer iterations.
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.
        **kwargs_solver
            Arbitrary keyword arguments for
            :py:func:`scipy.sparse.linalg.cg` solver for data IRLS and
            :py:func:`scipy.sparse.linalg.lsqr` solver for model IRLS when using
            numpy data and ``engine='scipy'`` (or
            :py:func:`pylops.optimization.solver.cg` and
            :py:func:`pylops.optimization.solver.cgls` when using cupy data or
            ``engine='pylops'``)

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        nouter = nouter if self.nouter is None else self.nouter
        if x is not None:
            self.x0 = array_copy(x)
            self.y = self.y - self.Op.matvec(x)
        else:
            x = array_zeros(self.y, int(self.Op.shape[1]))

        # choose xold to ensure tolerance test is passed initially
        xold = array_copy(x) + np.inf
        while self.iiter < nouter and array_vector_norm(x - xold) >= self.tolIRLS:
            showstep = (
                True
                if show
                and (
                    self.iiter < itershow[0]
                    or nouter - self.iiter < itershow[1]
                    or self.iiter % itershow[2] == 0
                )
                else False
            )
            xold = array_copy(x)
            x = self.step(x, engine, showstep, **kwargs_solver)
            self.callback(x)
            # check if any callback has raised a stop flag
            stop = _callback_stop(self.callbacks)
            if stop:
                break

        # adding initial guess
        if hasattr(self, "x0"):
            x = self.x0 + x
        return x

    def finalize(self, show: bool = False) -> None:
        r"""Finalize solver

        Parameters
        ----------
        show : :obj:`bool`, optional
            Display finalize log

        """
        self.tend = time.time()
        self.telapsed = self.tend - self.tstart
        self.nouter = self.iiter
        if show:
            self._print_finalize()

    def solve(
        self,
        y: NDArray,
        x0: NDArray | None = None,
        nouter: int = 10,
        threshR: bool = False,
        epsR: float = 1e-10,
        epsI: float = 1e-10,
        tolIRLS: float = 1e-10,
        kind: Tirlskind = "data",
        warm: bool = False,
        engine: Tsolverengine = "scipy",
        preallocate: bool = False,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
        **kwargs_solver,
    ) -> tuple[NDArray, int]:
        r"""Run entire solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        x0 : :obj:`numpy.ndarray`, optional
            Initial guess of size :math:`[N \times 1]`. If ``None``, initialize
            internally as zero vector
        nouter : :obj:`int`, optional
            Number of outer iterations
        threshR : :obj:`bool`, optional
            Apply thresholding in creation of weight (``True``)
            or damping (``False``)
        epsR : :obj:`float`, optional
            Damping to be applied to residuals for weighting term
        epsI : :obj:`float`, optional
            Tikhonov damping
        tolIRLS : :obj:`float`, optional
            Tolerance. Stop outer iterations if difference between inverted model
            at subsequent iterations is smaller than ``tolIRLS``
        warm  : :obj:`bool`, optional
            Warm start each inversion inner step with previous estimate (``True``) or not (``False``).
            This only applies to ``kind="data"`` and ``kind="datamodel"``
        kind : :obj:`str`, optional
            Kind of solver (``data`` or ``model``)
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display setup log
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.
        **kwargs_solver
            Arbitrary keyword arguments for
            :py:func:`scipy.sparse.linalg.cg` solver for data IRLS and
            :py:func:`scipy.sparse.linalg.lsqr` solver for model IRLS when using
            numpy data(or :py:func:`pylops.optimization.solver.cg` and
            :py:func:`pylops.optimization.solver.cgls` when using cupy data)

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[N \times 1]`
        nouter : :obj:`int`
            Number of effective outer iterations

        """
        self.setup(
            y=y,
            threshR=threshR,
            epsR=epsR,
            epsI=epsI,
            tolIRLS=tolIRLS,
            warm=warm,
            kind=kind,
            preallocate=preallocate,
            show=show,
        )
        if x0 is None:
            x0 = array_zeros(self.y, int(self.Op.shape[1]))
        x = self.run(
            x0,
            nouter=nouter,
            engine=engine,
            show=show,
            itershow=itershow,
            **kwargs_solver,
        )
        self.finalize(show)
        return x, self.iiter


@xp_capabilities(
    jax_jit=False,
    allow_dask_compute=False,
    skip_backends=(
        (
            "array_api_strict",
            "fancy-index scatter in _ColumnLinearOperator._matvec and OMP.finalize is unsupported",
        ),
    ),
    reason="eager Python control flow with data-dependent column selection and fancy-index scatter (unsupported by array_api_strict)",
)
class OMP(Solver):
    r"""Orthogonal Matching Pursuit (OMP).

    Solve an optimization problem with :math:`L_0` regularization function given
    the operator ``Op`` and data ``y``. The operator can be real or complex,
    and should ideally be either square :math:`N=M` or underdetermined
    :math:`N<M`.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.
    can_preallocate : :obj:`bool`
        Whether the input data supports in-place preallocation (``False`` for
        JAX arrays or when ``PYLOPS_ARRAY_API=1``).
    norms : :obj:`numpy.ndarray`
        Vector of size :math:`[Nbasis \times 1]` containing the
        norms of each column of the ``Opbasis`` operator. Available
        only after ``setup`` is called.
    res : :obj:`numpy.ndarray`
        Residual vector of size :math:`[N \times 1]`. Available only
        after ``setup`` is called and updated at each call to ``step``.
    cost : :obj:`list`
        History of the L2 norm of the residual. Available only after
        ``setup`` is called and updated at each call to ``step``.
    iiter : :obj:`int`
        Current iteration number. Available only after
        ``setup`` is called and updated at each call to ``step``.

    See Also
    --------
    ISTA: Iterative Shrinkage-Thresholding Algorithm (ISTA).
    FISTA: Fast Iterative Shrinkage-Thresholding Algorithm (FISTA).
    SPGL1: Spectral Projected-Gradient for L1 norm (SPGL1).
    SplitBregman: Split Bregman for mixed L2-L1 norms.

    Notes
    -----
    Solves the following optimization problem for the operator
    :math:`\mathbf{Op}` and the data :math:`\mathbf{y}`:

    .. math::
            \|\mathbf{x}\|_0 \quad  \text{subject to} \quad
            \|\mathbf{Op}\,\mathbf{x}-\mathbf{y}\|_2^2 \leq \sigma^2,

    using Orthogonal Matching Pursuit (OMP). This is a very
    simple iterative algorithm which applies the following step:

    .. math::
        \DeclareMathOperator*{\argmin}{arg\,min}
        \DeclareMathOperator*{\argmax}{arg\,max}
        \Lambda_k = \Lambda_{k-1} \cup \left\{\argmax_j
        \left|\mathbf{Op}^{j H}\,\mathbf{r}_k\right| \right\} \\
        \mathbf{x}_k = \argmin_{\mathbf{x}}
        \left\|\mathbf{Op}_{\Lambda_k}\,\mathbf{x} - \mathbf{y}\right\|_2^2

    where :math:`\mathbf{Op}^j` is the :math:`j`-th column of the operator,
    :math:`\mathbf{r}_k` is the residual at iteration :math:`k`, and
    :math:`\mathbf{Op}_{\Lambda_k}` is the operator restricted to the columns
    in the set :math:`\Lambda_k`.

    Note that by choosing ``niter_inner=0`` the basic Matching Pursuit (MP)
    algorithm is implemented instead. In other words, instead of solving an
    optimization at each iteration to find the best :math:`\mathbf{x}` for the
    currently selected basis functions, either the vector :math:`\mathbf{x}`
    is just updated at the new basis function by adding the value from
    the inner product :math:`\mathbf{Op}_j^H\,\mathbf{r}_k` to the current value
    (``optimal_coeff=False``) or the optimal coefficient that minimizes the norm
    of the residual :math:`\mathbf{r} - c * \mathbf{Op}^j` is estimated
    (``optimal_coeff=True``) and added to the current value.

    In the case the MP solver is used, it is highly recommended to provide a
    normalized basis function. If different basis have different norms, the
    solver is likely to diverge. Similar observations apply to OMP, even
    though mild unbalancing between the basis is generally properly handled.
    Two possible ways to handle the scenario fo non-normalized basis functions
    are:

        - Find the normalization factor of the the basis functions before
          running the solver (this is done by choosing ``normalizecols=True``);
        - Find the optimal coefficient that minimizes the norm of the residual
          :math:`\mathbf{r} - c * \mathbf{Op}^j` at every iteration (this is
          done by choosing ``optimal_coeff=True``).

    Finally, when the operator is a chain of operators, with the right-most
    representing the basis function, if the operator of the basis function is
    provided in the ``Opbasis`` parameter, the solver will use this operator
    to find the normalization factor for each column of the operator.

    """

    def _print_setup(self, xcomplex: bool = False) -> None:
        self._print_solver("(Only MP)" if self.niter_inner == 0 else "", nbar=55)

        strpar = (
            f"sigma = {self.sigma:.2e}\tniter_outer = {self.niter_outer}\n"
            f"niter_inner = {self.niter_inner}\tnormalization={self.normalizecols}"
        )
        print(strpar)
        print("-" * 55)
        if not xcomplex:
            head1 = "    Itn           x[0]              r2norm"
        else:
            head1 = "    Itn              x[0]                  r2norm"
        print(head1)

    def _print_step(self, x: NDArray) -> None:
        is_c = array_namespace(x).isdtype(x.dtype, "complex floating")
        strx = f"{complex(x[0]):1.2e}   " if is_c else f"{float(x[0]):11.4e}"
        str1 = f"{self.iiter:6g}        " + strx
        str2 = f"         {float(self.cost[-1]):10.3e}"
        print(str1 + str2)

    def memory_usage(
        self,
        niter_outer: int = 10,
        show: bool = False,
        unit: Tmemunit = "B",
    ) -> float:
        """Compute memory usage of the solver

        .. note:: The memory usage is computed assuming that
        ``engine="pylops"`` is used. When ``engine="scipy"`` is
        used instead, :func:`scipy.sparse.linalg.lsqr` may consume
        more memory.

        Parameters
        ----------
        niter_outer : :obj:`int`, optional
            Number of iterations of outer loop (upper bound of the number
            of selected columns, which sets the size of the inner solver)
        show : :obj:`bool`, optional
            Display memory usage
        unit: :obj:`str`, optional
            Unit used to display memory usage (
            ``B``, ``KB``, ``MB`` or ``GB``)

        Returns
        -------
        memuse : :obj:`float`
            Memory usage in bytes

        """
        # Get number of bytes of dtype used in the solver
        nbytes = np.dtype(self.Op.dtype).itemsize

        # Setup: y, res
        memuse = (2 * self.Op.shape[0]) * nbytes

        # Step (additional variables to those in setup): cres, cres_abs
        memuse += (2 * self.Op.shape[1]) * nbytes

        # Inner solver (CGLS on [N x niter_outer] system, y is shared)
        memuse += (5 * niter_outer + 2 * self.Op.shape[0]) * nbytes

        if show:
            print(f"OMP predicted memory usage: {memuse / _units[unit]:.2f} {unit}")

        return memuse

    def setup(
        self,
        y: NDArray,
        niter_outer: int = 10,
        niter_inner: int = 40,
        sigma: float = 1e-4,
        normalizecols: bool = False,
        Opbasis: Optional["LinearOperator"] = None,
        optimal_coeff: bool = False,
        preallocate: bool = False,
        show: bool = False,
    ) -> None:
        r"""Setup solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        niter_outer : :obj:`int`, optional
            Number of iterations of outer loop
        niter_inner : :obj:`int`, optional
            Number of iterations of inner loop. By choosing ``niter_inner=0``, the
            Matching Pursuit (MP) algorithm is implemented.
        sigma : :obj:`list`
            Maximum :math:`L_2` norm of residual. When smaller stop iterations.
        normalizecols : :obj:`list`, optional
            Normalize columns (``True``) or not (``False``). Note that this can be
            expensive as it requires applying the forward operator
            :math:`n_{cols}` times to unit vectors (i.e., containing 1 at
            position j and zero otherwise); use only when the columns of the
            operator are expected to have highly varying norms.
        Opbasis : :obj:`pylops.LinearOperator`
            Operator representing the basis functions. If ``None``, the entire
            operator used for inversion `Op` is used.
        optimal_coeff : :obj:`bool`, optional
            Estimate optimal coefficient that minimizes the norm of the residual
            :math:`\mathbf{r} - c * \mathbf{Op}^j) norm (``True``) or use the
            directly the value from the inner product
            :math:`\mathbf{Op}_j^H\,\mathbf{r}_k`.
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display setup log

        """
        self.y = y
        self.niter_outer = niter_outer
        self.niter_inner = niter_inner
        self.sigma = sigma
        self.normalizecols = normalizecols
        self.Opbasis = Opbasis if Opbasis is not None else self.Op
        self.optimal_coeff = optimal_coeff

        self.ncp = get_array_module(y)
        self.can_preallocate = supports_preallocate(y)
        self._setpreallocate(preallocate)

        # find normalization factor for each column
        if self.normalizecols:
            ncols = int(self.Opbasis.shape[1])
            unit_dtype = y.dtype if deps.array_api_enabled else self.Opbasis.dtype
            norms = []
            for icol in range(ncols):
                unit = array_zeros(y, ncols, dtype=self.Opbasis.dtype)
                unit = inplace_set(self.ncp.asarray(1, dtype=unit_dtype), unit, icol)
                norms.append(array_vector_norm(self.Opbasis.matvec(unit)))
            self.norms = self.ncp.stack(norms)

        # create variables to track the residual norm and iterations
        self.res = array_copy(self.y)
        self.cost = [
            float(array_vector_norm(self.res)),
        ]
        self.iiter = 0

        if show:
            self._print_setup()

    def step(
        self,
        x: NDArray,
        cols: InputDimsLike,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        **kwargs_solver,
    ) -> NDArray:
        r"""Run one step of solver

        Parameters
        ----------
        x : :obj:`list` or :obj:`numpy.ndarray`
            Current model vector to be updated by a step of OMP
        cols : :obj:`list`
            Current list of chosen elements of vector x to be updated by a step of OMP
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        show : :obj:`bool`, optional
            Display iteration log
        **kwargs_solver
            Arbitrary keyword arguments for
            :py:func:`scipy.sparse.linalg.lsqr` solver when using
            numpy data and ``engine='scipy'`` (or
            :py:func:`pylops.optimization.solver.cgls` when using cupy
            data or ``engine='pylops'``)

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Updated model vector
        cols : :obj:`list`
            Current list of chosen elements

        """
        # add preallocate to keywords of solver
        if self.preallocate and (
            engine == "pylops" or not is_numpy_namespace(self.ncp)
        ):
            kwargs_solver["preallocate"] = True

        # compute inner products
        cres = self.Op.rmatvec(self.res)
        if self.normalizecols:
            cres = cres / self.norms
        cres_abs = self.ncp.abs(cres)
        # choose column with max cres
        cres_max = self.ncp.max(cres_abs)
        imax = self.ncp.nonzero(cres_abs == cres_max)[0]
        nimax = imax.shape[0]
        if nimax > 1:
            imax = imax[int(np.random.permutation(nimax)[0])]
        else:
            imax = imax[0]
        imax_int = int(imax)
        # update active set
        if imax_int not in cols:
            addnew = True
            cols.append(imax_int)
        else:
            addnew = False
            imax_in_cols = cols.index(imax_int)

        # estimate model for current set of columns
        if self.niter_inner == 0:
            # MP update
            Opcol = self.Op.apply_columns(
                [
                    imax_int,
                ]
            )
            if not self.optimal_coeff:
                # update with coefficient that maximizes the inner product
                coeff = cres[imax_int]
                if not self.preallocate:
                    self.res = self.res - Opcol.matvec(
                        coeff * self.ncp.ones(1, dtype=self.res.dtype)
                    )
                else:
                    self.ncp.subtract(
                        self.res,
                        Opcol.matvec(coeff * self.ncp.ones(1, dtype=self.res.dtype)),
                        out=self.res,
                    )
                if addnew:
                    x.append(coeff)
                else:
                    x[imax_in_cols] = x[imax_in_cols] + coeff
            else:
                # find optimal coefficient that minimizes the residual (r - cres * col)
                col_dtype = self.y.dtype if deps.array_api_enabled else Opcol.dtype
                col = Opcol.matvec(self.ncp.ones(1, dtype=col_dtype))
                cresopt = (Opcol.rmatvec(self.res) / Opcol.rmatvec(col))[0]
                if not self.preallocate:
                    self.res = self.res - Opcol.matvec(
                        cresopt * self.ncp.ones(1, dtype=self.res.dtype)
                    )
                else:
                    self.ncp.subtract(
                        self.res,
                        Opcol.matvec(cresopt * self.ncp.ones(1, dtype=self.res.dtype)),
                        out=self.res,
                    )
                if addnew:
                    x.append(cresopt)
                else:
                    x[imax_in_cols] = x[imax_in_cols] + cresopt
        else:
            # OMP update
            Opcol = self.Op.apply_columns(cols)
            if engine == "scipy" and is_numpy_namespace(self.ncp):
                x = lsqr(Opcol, self.y, iter_lim=self.niter_inner, **kwargs_solver)[0]
            elif engine == "pylops" or not is_numpy_namespace(self.ncp):
                x = cgls(
                    Opcol,
                    self.y,
                    array_zeros(self.y, int(Opcol.shape[1]), dtype=Opcol.dtype),
                    niter=self.niter_inner,
                    **kwargs_solver,
                )[0]
            if not self.preallocate:
                self.res = self.y - Opcol.matvec(x)
            else:
                self.res = Opcol.matvec(x)
                self.ncp.subtract(self.res, self.y, out=self.res)

        self.iiter += 1
        self.cost.append(float(array_vector_norm(self.res)))
        if show:
            self._print_step(x)
        return x, cols

    def run(
        self,
        x: NDArray,
        cols: InputDimsLike,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
    ) -> tuple[NDArray, InputDimsLike]:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of IRLS
        cols : :obj:`list`
            Current list of chosen elements of vector x to be updated by a step of OMP
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`
        cols : :obj:`list`
            Current list of chosen elements

        """
        while self.iiter < self.niter_outer and self.cost[self.iiter] > self.sigma:
            showstep = (
                True
                if show
                and (
                    self.iiter < itershow[0]
                    or self.niter_outer - self.iiter < itershow[1]
                    or self.iiter % itershow[2] == 0
                )
                else False
            )
            x, cols = self.step(x, cols, engine, showstep)
            self.callback(x, cols)
            # check if any callback has raised a stop flag
            stop = _callback_stop(self.callbacks)
            if stop:
                break
        return x, cols

    def finalize(
        self,
        x: NDArray,
        cols: InputDimsLike,
        show: bool = False,
    ) -> NDArray:
        r"""Finalize solver

        Parameters
        ----------
        x : :obj:`list` or :obj:`numpy.ndarray`
            Current model vector to be updated by a step of OMP
        cols : :obj:`list`
            Current list of chosen elements of vector x to be updated by a step of OMP
        show : :obj:`bool`, optional
            Display finalize log

        Returns
        -------
        xfin : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        self.tend = time.time()
        self.telapsed = self.tend - self.tstart
        self.cost = np.array(self.cost)
        self.nouter = self.iiter

        xfin = array_zeros(self.y, int(self.Op.shape[1]), dtype=self.Op.dtype)
        x_arr = (
            self.ncp.stack(x)
            if isinstance(x, list) and len(x) > 0 and hasattr(x[0], "ndim")
            else self.ncp.asarray(x)
        )
        xfin = inplace_set(x_arr, xfin, self.ncp.asarray(cols))

        if show:
            self._print_finalize(nbar=55)
        return xfin

    def solve(
        self,
        y: NDArray,
        niter_outer: int = 10,
        niter_inner: int = 40,
        sigma: float = 1e-4,
        normalizecols: bool = False,
        Opbasis: Optional["LinearOperator"] = None,
        optimal_coeff: bool = False,
        engine: Tsolverengine = "scipy",
        preallocate: bool = False,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
    ) -> tuple[NDArray, int, NDArray]:
        r"""Run entire solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        niter_outer : :obj:`int`, optional
            Number of iterations of outer loop
        niter_inner : :obj:`int`, optional
            Number of iterations of inner loop. By choosing ``niter_inner=0``, the
            Matching Pursuit (MP) algorithm is implemented.
        sigma : :obj:`list`
            Maximum :math:`L_2` norm of residual. When smaller stop iterations.
        normalizecols : :obj:`list`, optional
            Normalize columns (``True``) or not (``False``). Note that this can be
            expensive as it requires applying the forward operator
            :math:`n_{cols}` times to unit vectors (i.e., containing 1 at
            position j and zero otherwise); use only when the columns of the
            operator are expected to have highly varying norms.
        Opbasis : :obj:`pylops.LinearOperator`
            Operator representing the basis functions. If ``None``, the entire
            operator used for inversion `Op` is used.
        optimal_coeff : :obj:`bool`, optional
            Estimate optimal coefficient that minimizes the norm of the residual
            :math:`\mathbf{r} - c * \mathbf{Op}^j) norm (``True``) or use the
            directly the value from the inner product
            :math:`\mathbf{Op}_j^H\,\mathbf{r}_k`.
        engine : :obj:`str`, optional
            .. versionadded:: 2.6.0

            Solver to use (``scipy`` or ``pylops``)
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`
        niter_outer : :obj:`int`
            Number of effective outer iterations
        cost : :obj:`numpy.ndarray`, optional
            History of cost function

        """
        self.setup(
            y,
            niter_outer=niter_outer,
            niter_inner=niter_inner,
            sigma=sigma,
            normalizecols=normalizecols,
            Opbasis=Opbasis,
            optimal_coeff=optimal_coeff,
            preallocate=preallocate,
            show=show,
        )
        x: list[NDArray] = []
        cols: list[InputDimsLike] = []
        x, cols = self.run(x, cols, engine=engine, show=show, itershow=itershow)
        x = self.finalize(x, cols, show)
        return x, self.nouter, self.cost


@xp_capabilities(
    jax_jit=False,
    allow_dask_compute=False,
    reason="eager Python control flow; pass alpha explicitly on generic backends",
)
class ISTA(Solver):
    r"""Iterative Shrinkage-Thresholding Algorithm (ISTA).

    Solve an optimization problem with :math:`L_p, \; p=0, 0.5, 1`
    regularization, given the operator ``Op`` and data ``y``. The operator
    can be real or complex, and should ideally be either square :math:`N=M`
    or underdetermined :math:`N<M`.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.
    can_preallocate : :obj:`bool`
        Whether the input data supports in-place preallocation (``False`` for
        JAX arrays or when ``PYLOPS_ARRAY_API=1``).
    Opmatvec : :obj:`callable`
        Function handle to ``Op.matvec`` or ``Op.matmat``
        depending on the number of dimensions of ``y``.
    Oprmatvec : :obj:`callable`
        Function handle to ``Op.rmatvec`` or ``Op.rmatmat``
        depending on the number of dimensions of ``y``.
    SOpmatvec : :obj:`callable`
        Function handle to ``SOp.matvec`` or ``SOp.matmat``
        depending on the number of dimensions of ``y``.
    SOprmatvec : :obj:`callable`
        Function handle to ``SOp.rmatvec`` or ``SOp.rmatmat``
        depending on the number of dimensions of ``y``.
    threshf : :obj:`callable`
        Function handle to the chosen thresholding method.
    thresh : :obj:`float`
        Threshold.
    res : :obj:`numpy.ndarray`
        Residual vector of size :math:`[N \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    grad : :obj:`numpy.ndarray`
        Gradient vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    x_unthesh : :obj:`numpy.ndarray`
        Unthresholded model vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    xold : :obj:`numpy.ndarray`
        Old model vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    SOpx_unthesh : :obj:`numpy.ndarray`
        Old model vector pre-multiplied by the regularization operator
        of size :math:`[M_S \times 1]` used in the solver when ``preallocate=True``.
        Available only after ``setup`` is called and updated at each call to ``step``.
    normresold : :obj:`float`
        Old norm of the residual.
    t : :obj:`float`
        FISTA auxiliary coefficient (not used in ISTA).
    cost : :obj:`list`
        History of cost function (including regularization terms). Available
        only after ``setup`` is called and updated at each call to ``step``.
    iiter : :obj:`int`
        Current iteration number. Available only after
        ``setup`` is called and updated at each call to ``step``.

    Raises
    ------
    NotImplementedError
        If ``threshkind`` is different from hard, soft, half, soft-percentile,
        or half-percentile
    ValueError
        If ``perc=None`` when ``threshkind`` is soft-percentile or
        half-percentile
    ValueError
        If ``adaptive=True`` and ``threshkind`` is not soft or
        ``perc`` is not None
    ValueError
        If ``monitorres=True`` and residual increases

    See Also
    --------
    OMP: Orthogonal Matching Pursuit (OMP).
    FISTA: Fast Iterative Shrinkage-Thresholding Algorithm (FISTA).
    SPGL1: Spectral Projected-Gradient for L1 norm (SPGL1).
    SplitBregman: Split Bregman for mixed L2-L1 norms.

    Notes
    -----
    Solves the following *synthesis* problem for the operator
    :math:`\mathbf{Op}` and the data :math:`\mathbf{y}` and
    :math:`p=0, 0.5, 1`:

    .. math::
        J = \frac{1}{2}\|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_2^2 +
            \frac{\epsilon}{2} \|\mathbf{x}\|_p

    or the *analysis* problem:

    .. math::
        J = \frac{1}{2}\|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_2^2 +
            \frac{\epsilon}{2} \|\mathbf{SOp}^H\,\mathbf{x}\|_p

    if ``SOp`` is provided. Note that in the first case, ``SOp`` should be
    assimilated in the modelling operator (i.e., ``Op=GOp * SOp``).

    Here, :math:`\|\mathbf{x}\|_0` is the number of non-zero elements of
    :math:`\mathbf{x}`, :math:`\|\mathbf{x}\|_1 = \sum_i |x_i|`, and
    :math:`\|\mathbf{x}\|_{1/2} = \frac{1}{2} \sum_i |x_i|^{1/2}`
    (note that the half-thresholding rule with threshold
    :math:`\epsilon \alpha /2` is effectively the proximal operator
    of :math:`\frac{\epsilon \alpha}{4} \sum_i |x_i|^{1/2}`).

    The Iterative Shrinkage-Thresholding Algorithms (ISTA) [1]_ is used.
    This is a very simple iterative algorithm which applies the following step:

    .. math::
        \mathbf{x}^{(i+1)} = T_{(\epsilon \alpha /2, p)} \left(\mathbf{x}^{(i)} +
        \alpha\,\mathbf{Op}^H \left(\mathbf{y} - \mathbf{Op}\,\mathbf{x}^{(i)}\right)\right)

    or

    .. math::
        \mathbf{x}^{(i+1)} = \mathbf{SOp}\,\left\{T_{(\epsilon \alpha /2, p)}
        \mathbf{SOp}^H\,\left(\mathbf{x}^{(i)} + \alpha\,\mathbf{Op}^H \left(\mathbf{y} -
        \mathbf{Op} \,\mathbf{x}^{(i)}\right)\right)\right\}

    where :math:`\epsilon \alpha /2` is the threshold and :math:`T_{(\tau, p)}`
    is the thresholding rule. The most common variant of ISTA uses the
    so-called soft-thresholding rule :math:`T(\tau, p=1)`. Alternatively an
    hard-thresholding rule is used in the case of :math:`p=0` or a half-thresholding
    rule is used in the case of :math:`p=1/2`. Finally, percentile bases thresholds
    are also implemented: the damping factor is not used anymore an the
    threshold changes at every iteration based on the computed percentile.

    For soft-thresholding, when ``adaptive=True``, the threshold is reweighted at
    every iteration as in the reweighted :math:`\ell_1` minimization of [2]_: the
    threshold of the :math:`j`-th element at iteration :math:`i+1` is multiplied by
    :math:`w_j = 1 / (|x_j^{(i)}| + \delta)`, where :math:`\delta` is
    ``adaptive_damp`` (unit weights are used at the first iteration). This is
    effectively a majorization-minimization scheme for the log-sum objective function:

    .. math::
        J = \frac{1}{2}\|\mathbf{y} - \mathbf{Op}\,\mathbf{x}\|_2^2 +
            \frac{\epsilon}{2} \sum_j \log\left(1 + \frac{|x_j|}{\delta}\right)

    where :math:`x_j` is replaced by :math:`(\mathbf{SOp}^H\,\mathbf{x})_j` in
    the analysis problem. Note that this is the actual objective function
    reported in the cost history when ``adaptive=True``.

    .. [1] Daubechies, I., Defrise, M., and De Mol, C., “An iterative
       thresholding algorithm for linear inverse problems with a sparsity
       constraint”, Communications on pure and applied mathematics, vol. 57,
       pp. 1413-1457. 2004.
    .. [2] Candès, E. J., Wakin, M. B., and Boyd, S. P., “Enhancing sparsity
       by reweighted ℓ1 minimization”, Journal of Fourier Analysis and
       Applications, vol. 14, pp. 877-905. 2008.

    """

    def _print_setup(self) -> None:
        self._print_solver(f" ({self.threshkind} thresholding)")
        if self.niter is not None:
            strpar = f"eps = {self.eps:10e}\ttol = {self.tol:10e}\tniter = {self.niter}"
        else:
            strpar = f"eps = {self.eps:10e}\ttol = {self.tol:10e}"
        if self.perc is None:
            strpar1 = f"alpha = {self.alpha:10e}\tthresh = {self.thresh:10e}"
        else:
            strpar1 = f"alpha = {self.alpha:10e}\tperc = {self.perc:.1f}"
        head1 = "   Itn          x[0]              r2norm     r12norm     xupdate"
        print(strpar)
        print(strpar1)
        print("-" * 80)
        print(head1)

    def _print_step(
        self,
        x: NDArray,
        costdata: float,
        costreg: float,
        xupdate: float,
    ) -> None:
        is_c = array_namespace(x).isdtype(x.dtype, "complex floating")
        strx = (
            f"  {complex(x[0]):1.2e}   "
            if is_c
            else f"     {float(x[0]):11.4e}        "
        )
        msg = (
            f"{self.iiter:6g} "
            + strx
            + f"{float(costdata):10.3e}   {float(costdata + costreg):9.3e}  {float(xupdate):10.3e}"
        )
        print(msg)

    def memory_usage(
        self,
        SOp: LinearOperator | None = None,
        show: bool = False,
        unit: Tmemunit = "B",
        adaptive: bool = False,
    ) -> float:
        """Compute memory usage of the solver

        Parameters
        ----------
        SOp : :obj:`pylops.LinearOperator`, optional
            Sparsifying transform (if used in ``setup``)
        show : :obj:`bool`, optional
            Display memory usage
        unit: :obj:`str`, optional
            Unit used to display memory usage (
            ``B``, ``KB``, ``MB`` or ``GB``)
        adaptive : :obj:`bool`, optional
            .. versionadded:: 2.10.0

            Adaptive thresholding (if used in ``setup``)

        Returns
        -------
        memuse : :obj:`float`
            Memory usage in bytes

        """
        # Get number of bytes of dtype used in the solver
        nbytes = np.dtype(self.Op.dtype).itemsize

        # Setup: x0 - y
        memuse = (self.Op.shape[1] + self.Op.shape[0]) * nbytes

        # Step (additional variables to those in setup): xold, grad, x_unthesh - res
        memuse += (3 * self.Op.shape[1] + self.Op.shape[0]) * nbytes

        # Sparsifying transform: SOpx_unthesh
        if SOp is not None:
            memuse += SOp.shape[1] * np.dtype(SOp.dtype).itemsize

        # Adaptive thresholding: adaptive_weights (real-valued, coefficient space)
        if adaptive:
            ncoeffs, cdtype = (
                (self.Op.shape[1], self.Op.dtype)
                if SOp is None
                else (SOp.shape[1], SOp.dtype)
            )
            memuse += ncoeffs * np.dtype(get_real_dtype(cdtype)).itemsize

        if show:
            print(f"ISTA predicted memory usage: {memuse / _units[unit]:.2f} {unit}")

        return memuse

    def setup(
        self,
        y: NDArray,
        x0: NDArray | None = None,
        niter: int | None = None,
        SOp: LinearOperator | None = None,
        eps: float = 0.1,
        alpha: float | None = None,
        eigsdict: dict[str, Any] | None = None,
        tol: float = 1e-10,
        threshkind: Tthreshkind = "soft",
        perc: float | None = None,
        decay: NDArray | None = None,
        monitorres: bool = False,
        preallocate: bool = False,
        show: bool = False,
        adaptive: bool = False,
        adaptive_damp: float = 0.01,
    ) -> NDArray:
        r"""Setup solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]` or :math:`[N \times R]` where
            a solution for multiple right-hand-side is found when ``R>1``.
        x0: :obj:`numpy.ndarray`, optional
            Initial guess
        niter : :obj:`int`
            Number of iterations
        SOp : :obj:`pylops.LinearOperator`, optional
            Regularization operator (use when solving the analysis problem)
        eps : :obj:`float`, optional
            Sparsity damping
        alpha : :obj:`float`, optional
            Step size. To guarantee convergence, ensure
            :math:`\alpha \le 1/\lambda_\text{max}`, where :math:`\lambda_\text{max}`
            is the largest eigenvalue of :math:`\mathbf{Op}^H\mathbf{Op}`.
            If ``None``, the maximum eigenvalue is estimated and the optimal step size
            is chosen as :math:`1/\lambda_\text{max}`. If provided, the
            convergence criterion will not be checked internally.
        eigsdict : :obj:`dict`, optional
            Dictionary of parameters to be passed to :func:`pylops.LinearOperator.eigs` method
            when computing the maximum eigenvalue
        tol : :obj:`float`, optional
            Tolerance. Stop iterations if difference between inverted model
            at subsequent iterations is smaller than ``tol``
        threshkind : :obj:`str`, optional
            Kind of thresholding ('hard', 'soft', 'half', 'hard-percentile',
            'soft-percentile', or 'half-percentile' - 'soft' used as default)
        perc : :obj:`float`, optional
            Percentile, as percentage of values to be kept by thresholding (to be
            provided when thresholding is soft-percentile or half-percentile)
        decay : :obj:`numpy.ndarray`, optional
            Decay factor to be applied to thresholding during iterations
        monitorres : :obj:`bool`, optional
            Monitor that residual is decreasing
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display setup log

        adaptive : :obj:`bool`, optional
            .. versionadded:: 2.10.0

            Use reweighted soft-thresholding with weights inversely proportional
            to the previous coefficient magnitudes plus ``adaptive_damp``. The
            first step uses unit weights. Only ordinary soft-thresholding is
            supported. The reported cost uses a log-sum penalty when
            reweighting is enabled.
        adaptive_damp : :obj:`float`, optional
            .. versionadded:: 2.10.0

            Damping added to the coefficient magnitudes when computing the
            adaptive weights (and used to scale the log-sum penalty in the
            reported cost). Only used when ``adaptive=True``.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Initial model vector

        """
        self.y = y
        self.SOp = SOp
        self.niter = niter
        self.eps = eps
        self.eigsdict = {} if eigsdict is None else eigsdict
        self.tol = tol
        self.threshkind = threshkind
        self.perc = perc
        self.decay = decay
        self.monitorres = monitorres

        self.ncp = get_array_module(y)
        self.can_preallocate = supports_preallocate(y)
        self._setpreallocate(preallocate)

        # choose matvec/rmatvec or matmat/rmatmat based on R
        if y.ndim > 1 and y.shape[1] > 1:
            self.Opmatvec = self.Op.matmat
            self.Oprmatvec = self.Op.rmatmat
            if self.SOp is not None:
                self.SOpmatvec = self.SOp.matmat
                self.SOprmatvec = self.SOp.rmatmat
        else:
            self.Opmatvec = self.Op.matvec
            self.Oprmatvec = self.Op.rmatvec
            if self.SOp is not None:
                self.SOpmatvec = self.SOp.matvec
                self.SOprmatvec = self.SOp.rmatvec

        # choose thresholding function
        if threshkind not in [
            "hard",
            "soft",
            "half",
            "hard-percentile",
            "soft-percentile",
            "half-percentile",
        ]:
            msg = (
                "`threshkind` must be hard, soft, half, "
                "hard-percentile, soft-percentile, "
                f"or half-percentile, got {threshkind}"
            )
            raise ValueError(msg)
        if (
            threshkind in ["hard-percentile", "soft-percentile", "half-percentile"]
            and perc is None
        ):
            msg = (
                "Provide a percentile when choosing hard-percentile, "
                "soft-percentile, or half-percentile thresholding"
            )
            raise ValueError(msg)

        self.threshf: Callable[[NDArray, float], NDArray]
        if threshkind == "soft":
            self.threshf = _softthreshold
        elif threshkind == "hard":
            self.threshf = _hardthreshold
        elif threshkind == "half":
            self.threshf = _halfthreshold
        elif threshkind == "hard-percentile":
            self.threshf = _hardthreshold_percentile
        elif threshkind == "soft-percentile":
            self.threshf = _softthreshold_percentile
        else:
            self.threshf = _halfthreshold_percentile

        # define adaptive thresholding parameters
        if adaptive and (threshkind != "soft" or perc is not None):
            msg = "Adaptive thresholding requires ordinary soft thresholding"
            raise ValueError(msg)
        self.adaptive = adaptive
        self.adaptive_damp = adaptive_damp
        self.adaptive_weights: NDArray | None = None

        # prepare decay (if not passed)
        if perc is None and decay is None:
            if deps.array_api_enabled:
                y_dev = _array_device(y)
                decay_dtype = self.ncp.real(
                    self.ncp.ones(1, dtype=y.dtype, device=y_dev)
                ).dtype
                self.decay = (
                    1.0
                    if niter is None
                    else self.ncp.ones(niter, dtype=decay_dtype, device=y_dev)
                )
            else:
                decay_dtype = get_real_dtype(self.Op.dtype)
                self.decay = (
                    1.0 if niter is None else self.ncp.ones(niter, dtype=decay_dtype)
                )

        # step size
        if alpha is not None:
            self.alpha = alpha
        elif not hasattr(self, "alpha"):
            # compute largest eigenvalues of Op^H * Op
            Op1 = self.Op.H @ self.Op
            if get_module_name(self.ncp) == "numpy":
                maxeig: float = np.abs(
                    Op1.eigs(
                        neigs=1,
                        symmetric=True,
                        **self.eigsdict,
                    )[0]
                )
            else:
                maxeig = np.abs(
                    power_iteration(
                        Op1,
                        dtype=Op1.dtype,
                        backend="cupy",
                        **self.eigsdict,
                    )[0]
                )
            self.alpha = 1.0 / maxeig

        # define threshold
        self.thresh = eps * self.alpha * 0.5

        # initialize model and cost function
        if x0 is None:
            if y.ndim == 1:
                x = array_zeros(y, int(self.Op.shape[1]), dtype=self.Op.dtype)
            else:
                x = array_zeros(
                    y, (int(self.Op.shape[1]), y.shape[1]), dtype=self.Op.dtype
                )
        else:
            if y.ndim != x0.ndim:
                # error for wrong dimensions
                msg = "Number of columns of x0 and data are not the same"
                raise ValueError(msg)
            elif x0.shape[0] != self.Op.shape[1]:
                # error for wrong shapes
                msg = "Operator and input vector have different shapes"
                raise ValueError(msg)
            else:
                x = array_copy(x0)

        # initialize other internal variables
        if self.preallocate:
            self.res = self.ncp.empty_like(y)
            self.grad = self.ncp.empty_like(x)
            self.x_unthesh = self.ncp.empty_like(x)
            self.xold = self.ncp.empty_like(x)
            if self.SOp is not None:
                self.SOpx_unthesh: NDArray = self.ncp.zeros(
                    self.SOp.shape[1], dtype=self.SOp.dtype
                )

        # create variable to track residual
        if monitorres:
            self.normresold = np.inf

        # for fista
        self.t = 1.0

        # create variables to track the residual norm and iterations
        self.cost: list[float] = []
        self.iiter = 0

        # print setup
        if show:
            self._print_setup()
        return x

    def _threshold_coefficients(self, coeffs: NDArray) -> NDArray:
        if self.perc is None:
            decay = (
                self.decay
                if isinstance(self.decay, (int, float))
                else self.decay[self.iiter]
            )
            thresh = decay * self.thresh
            if not self.adaptive:
                return self.threshf(coeffs, thresh)
            else:
                if self.adaptive_weights is not None:
                    thresh = thresh * self.adaptive_weights
                coeffs_thresh = _softthreshold(coeffs, thresh)
                self.adaptive_weights = 1.0 / (
                    self.ncp.abs(coeffs_thresh) + self.adaptive_damp
                )
                return coeffs_thresh
        else:
            return self.threshf(coeffs, 100 - self.perc)

    def _regularization_cost(self, x: NDArray) -> float:
        """Compute penalties for which the thresholding rules (applied with threshold
        eps * alpha / 2) are the proximal operators (see Notes)
        """
        if self.adaptive:
            reg = self.ncp.sum(self.ncp.log1p(self.ncp.abs(x) / self.adaptive_damp))
        elif "hard" in self.threshkind:
            reg = float(self.ncp.count_nonzero(x))
        elif "half" in self.threshkind:
            reg = 0.5 * self.ncp.sum(self.ncp.sqrt(self.ncp.abs(x)))
        else:
            reg = self.ncp.sum(self.ncp.abs(x))
        return 0.5 * self.eps * reg

    def step(self, x: NDArray, show: bool = False) -> tuple[NDArray, float]:
        r"""Run one step of solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by a step of ISTA
        show : :obj:`bool`, optional
            Display iteration log

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Updated model vector
        xupdate : :obj:`float`
            Norm of the update

        """
        # store old vector
        if self.preallocate:
            self.xold[:] = x[:]
        else:
            xold = array_copy(x)

        # compute residual
        if not self.preallocate:
            res: NDArray = self.y - self.Opmatvec(x)
        else:
            self.ncp.subtract(self.y, self.Opmatvec(x), out=self.res)

        if self.monitorres:
            self.normres = array_vector_norm(self.res if self.preallocate else res)
            if self.normres > self.normresold:
                msg = (
                    f"ISTA stopped at iteration {self.iiter} due to "
                    "residual increasing, consider modifying "
                    "eps and/or alpha..."
                )
                raise ValueError(msg)
            else:
                self.normresold = self.normres

        # compute gradient
        if not self.preallocate:
            grad: NDArray = self.alpha * (self.Oprmatvec(res))
        else:
            self.ncp.multiply(
                self.Oprmatvec(self.res),
                self.alpha,
                out=self.grad,
            )

        # update inverted model
        if not self.preallocate:
            x_unthesh: NDArray = x + grad
        else:
            self.ncp.add(
                x,
                self.grad,
                out=self.x_unthesh,
            )

        # apply SOp.H to current x
        if self.SOp is not None:
            if self.preallocate:
                self.SOpx_unthesh[:] = self.SOprmatvec(self.x_unthesh)
            else:
                SOpx_unthesh = self.SOprmatvec(x_unthesh)

        # threshold current solution or current solution projected onto SOp.H space
        if self.SOp is None:
            x_unthesh_or_SOpx_unthesh = (
                self.x_unthesh if self.preallocate else x_unthesh
            )
        else:
            x_unthesh_or_SOpx_unthesh = (
                self.SOpx_unthesh if self.preallocate else SOpx_unthesh
            )
        x_thresh = self._threshold_coefficients(x_unthesh_or_SOpx_unthesh)

        # apply SOp to thresholded x
        if self.SOp is not None:
            x = self.SOpmatvec(x_thresh)
        else:
            x = x_thresh

        # compute model update norm
        if not self.preallocate:
            xupdate = array_vector_norm(x - xold)
        else:
            self.ncp.subtract(
                x,
                self.xold,
                out=self.xold,
            )
            xupdate = array_vector_norm(self.xold)

        # compute cost functions
        if not self.preallocate:
            res = self.y - self.Opmatvec(x)
        else:
            self.ncp.subtract(self.y, self.Opmatvec(x), out=self.res)
        costdata = 0.5 * array_vector_norm(self.res if self.preallocate else res) ** 2
        costreg = self._regularization_cost(x_thresh)
        self.cost.append(float(costdata + costreg))

        self.iiter += 1
        if show:
            self._print_step(x, costdata, costreg, xupdate)
        return x, xupdate

    def run(
        self,
        x: NDArray,
        niter: int | None = None,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
    ) -> NDArray:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of CG
        niter : :obj:`int`, optional
            Number of iterations. Can be set to ``None`` if already
            provided in the setup call
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        xupdate = np.inf
        niter = self.niter if niter is None else niter
        if niter is None:
            msg = "`niter` must not be None"
            raise ValueError(msg)
        while self.iiter < niter and (
            xupdate > self.tol or (self.adaptive and self.iiter == 1)
        ):
            showstep = (
                True
                if show
                and (
                    self.iiter < itershow[0]
                    or niter - self.iiter < itershow[1]
                    or self.iiter % itershow[2] == 0
                )
                else False
            )
            x, xupdate = self.step(x, showstep)
            self.callback(x)
            # check if any callback has raised a stop flag
            stop = _callback_stop(self.callbacks)
            if stop:
                break
        if xupdate <= self.tol:
            logger.info("Update smaller that tolerance for iteration %d", self.iiter)
        return x

    def finalize(self, show: bool = False) -> None:
        r"""Finalize solver

        Parameters
        ----------
        show : :obj:`bool`, optional
            Display finalize log

        """
        self.tend = time.time()
        self.telapsed = self.tend - self.tstart
        self.cost = np.array(self.cost)
        if show:
            self._print_finalize()

    def solve(
        self,
        y: NDArray,
        x0: NDArray | None = None,
        niter: int | None = None,
        SOp: LinearOperator | None = None,
        eps: float = 0.1,
        alpha: float | None = None,
        eigsdict: dict[str, Any] | None = None,
        tol: float = 1e-10,
        threshkind: Tthreshkind = "soft",
        perc: float | None = None,
        decay: NDArray | None = None,
        monitorres: bool = False,
        preallocate: bool = False,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
        adaptive: bool = False,
        adaptive_damp: float = 0.01,
    ) -> tuple[NDArray, int, NDArray]:
        r"""Run entire solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        x0: :obj:`numpy.ndarray`, optional
            Initial guess
        niter : :obj:`int`
            Number of iterations
        SOp : :obj:`pylops.LinearOperator`, optional
            Regularization operator (use when solving the analysis problem)
        eps : :obj:`float`, optional
            Sparsity damping
        alpha : :obj:`float`, optional
            Step size. To guarantee convergence, ensure
            :math:`\alpha \le 1/\lambda_\text{max}`, where :math:`\lambda_\text{max}`
            is the largest eigenvalue of :math:`\mathbf{Op}^H\mathbf{Op}`.
            If ``None``, the maximum eigenvalue is estimated and the optimal step size
            is chosen as :math:`1/\lambda_\text{max}`. If provided, the
            convergence criterion will not be checked internally.
        eigsdict : :obj:`dict`, optional
            Dictionary of parameters to be passed to :func:`pylops.LinearOperator.eigs` method
            when computing the maximum eigenvalue
        tol : :obj:`float`, optional
            Tolerance. Stop iterations if difference between inverted model
            at subsequent iterations is smaller than ``tol``
        threshkind : :obj:`str`, optional
            Kind of thresholding ('hard', 'soft', 'half', 'hard-percentile',
            'soft-percentile', or 'half-percentile' - 'soft' used as default)
        perc : :obj:`float`, optional
            Percentile, as percentage of values to be kept by thresholding (to be
            provided when thresholding is soft-percentile or half-percentile)
        decay : :obj:`numpy.ndarray`, optional
            Decay factor to be applied to thresholding during iterations
        monitorres : :obj:`bool`, optional
            Monitor that residual is decreasing
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.

        adaptive : :obj:`bool`, optional
            .. versionadded:: 2.10.0

            Use reweighted soft-thresholding with weights inversely proportional
            to the previous coefficient magnitudes plus ``adaptive_damp``. The
            first step uses unit weights. Only ordinary soft-thresholding is
            supported. The reported cost uses a log-sum penalty when
            reweighting is enabled.
        adaptive_damp : :obj:`float`, optional
            .. versionadded:: 2.10.0

            Damping added to the coefficient magnitudes when computing the
            adaptive weights (and used to scale the log-sum penalty in the
            reported cost). Only used when ``adaptive=True``.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`
        niter : :obj:`int`
            Number of effective iterations
        cost : :obj:`numpy.ndarray`, optional
            History of cost function (including regularization term)

        .. versionchanged:: 2.10.0
            The regularization term is now consistent with ``threshkind``.
            Previously it was always computed as the L1 norm of the coefficients.

        """
        x = self.setup(
            y=y,
            x0=x0,
            niter=niter,
            SOp=SOp,
            eps=eps,
            alpha=alpha,
            eigsdict=eigsdict,
            tol=tol,
            threshkind=threshkind,
            perc=perc,
            decay=decay,
            monitorres=monitorres,
            preallocate=preallocate,
            show=show,
            adaptive=adaptive,
            adaptive_damp=adaptive_damp,
        )
        x = self.run(x, niter, show=show, itershow=itershow)
        self.finalize(show)
        return x, self.iiter, self.cost


@xp_capabilities(
    jax_jit=False,
    allow_dask_compute=False,
    reason="eager Python control flow; pass alpha explicitly on generic backends",
)
class FISTA(ISTA):
    r"""Fast Iterative Shrinkage-Thresholding Algorithm (FISTA).

    Solve an optimization problem with :math:`L_p, \; p=0, 0.5, 1`
    regularization, given the operator ``Op`` and data ``y``.
    The operator can be real or complex, and should ideally be either square
    :math:`N=M` or underdetermined :math:`N<M`.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.
    can_preallocate : :obj:`bool`
        Whether the input data supports in-place preallocation (``False`` for
        JAX arrays or when ``PYLOPS_ARRAY_API=1``).
    Opmatvec : :obj:`callable`
        Function handle to ``Op.matvec`` or ``Op.matmat``
        depending on the number of dimensions of ``y``.
    Oprmatvec : :obj:`callable`
        Function handle to ``Op.rmatvec`` or ``Op.rmatmat``
        depending on the number of dimensions of ``y``.
    SOpmatvec : :obj:`callable`
        Function handle to ``SOp.matvec`` or ``SOp.matmat``
        depending on the number of dimensions of ``y``.
    SOprmatvec : :obj:`callable`
        Function handle to ``SOp.rmatvec`` or ``SOp.rmatmat``
        depending on the number of dimensions of ``y``.
    threshf : :obj:`callable`
        Function handle to the chosen thresholding method.
    thresh : :obj:`float`
        Threshold.
    res : :obj:`numpy.ndarray`
        Residual vector of size :math:`[N \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    grad : :obj:`numpy.ndarray`
        Gradient vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    x_unthesh : :obj:`numpy.ndarray`
        Unthresholded model vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    xold : :obj:`numpy.ndarray`
        Old model vector of size :math:`[M \times 1]` used in the
        solver when ``preallocate=True``. Available only after ``setup``
        is called and updated at each call to ``step``.
    SOpx_unthesh : :obj:`numpy.ndarray`
        Old model vector pre-multiplied by the regularization operator
        of size :math:`[M_S \times 1]` used in the solver when ``preallocate=True``.
        Available only after ``setup`` is called and updated at each call to ``step``.
    normresold : :obj:`float`
        Old norm of the residual.
    t : :obj:`float`
        FISTA auxiliary coefficient (not used in ISTA).
    cost : :obj:`list`
        History of cost function (including regularization terms). Available
        only after ``setup`` is called and updated at each call to ``step``.
    iiter : :obj:`int`
        Current iteration number. Available only after
        ``setup`` is called and updated at each call to ``step``.

    Raises
    ------
    NotImplementedError
        If ``threshkind`` is different from hard, soft, half, soft-percentile,
        or half-percentile
    ValueError
        If ``perc=None`` when ``threshkind`` is soft-percentile or
        half-percentile
    ValueError
        If ``adaptive=True`` and ``threshkind`` is not soft or
        ``perc`` is not None

    See Also
    --------
    OMP: Orthogonal Matching Pursuit (OMP).
    ISTA: Iterative Shrinkage-Thresholding Algorithm (ISTA).
    SPGL1: Spectral Projected-Gradient for L1 norm (SPGL1).
    SplitBregman: Split Bregman for mixed L2-L1 norms.

    Notes
    -----
    Solves the same problem described in the Notes section of :class:`ISTA`
    using the Fast Iterative Shrinkage-Thresholding Algorithm (FISTA) [1]_.

    This is a modified version of the ISTA solver with improved convergence
    properties and limited additional computational cost.

    .. [1] Beck, A., and Teboulle, M., “A Fast Iterative Shrinkage-Thresholding
       Algorithm for Linear Inverse Problems”, SIAM Journal on
       Imaging Sciences, vol. 2, pp. 183-202. 2009.

    """

    def memory_usage(
        self,
        SOp: LinearOperator | None = None,
        show: bool = False,
        unit: Tmemunit = "B",
        adaptive: bool = False,
    ) -> float:
        """Compute memory usage of the solver

        Parameters
        ----------
        SOp : :obj:`pylops.LinearOperator`, optional
            Sparsifying transform (if used in ``setup``)
        show : :obj:`bool`, optional
            Display memory usage
        unit: :obj:`str`, optional
            Unit used to display memory usage (
            ``B``, ``KB``, ``MB`` or ``GB``)
        adaptive : :obj:`bool`, optional
            .. versionadded:: 2.10.0

            Adaptive thresholding (if used in ``setup``)

        Returns
        -------
        memuse : :obj:`float`
            Memory usage in bytes

        """
        # Get number of bytes of dtype used in the solver
        nbytes = np.dtype(self.Op.dtype).itemsize

        # Setup: x0 - y
        memuse = (self.Op.shape[1] + self.Op.shape[0]) * nbytes

        # Step (additional variables to those in setup): xold, grad, x_unthesh, z - res
        memuse += (4 * self.Op.shape[1] + self.Op.shape[0]) * nbytes

        # Sparsifying transform: SOpx_unthesh
        if SOp is not None:
            memuse += SOp.shape[1] * np.dtype(SOp.dtype).itemsize

        # Adaptive thresholding: adaptive_weights (real-valued, coefficient space)
        if adaptive:
            ncoeffs, cdtype = (
                (self.Op.shape[1], self.Op.dtype)
                if SOp is None
                else (SOp.shape[1], SOp.dtype)
            )
            memuse += ncoeffs * np.dtype(get_real_dtype(cdtype)).itemsize

        if show:
            print(f"FISTA predicted memory usage: {memuse / _units[unit]:.2f} {unit}")

        return memuse

    def step(
        self, x: NDArray, z: NDArray, show: bool = False
    ) -> tuple[NDArray, NDArray, float]:
        r"""Run one step of solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by a step of ISTA
        z : :obj:`numpy.ndarray`
            Current auxiliary model vector to be updated by a step of ISTA
        show : :obj:`bool`, optional
            Display iteration log

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Updated model vector
        z : :obj:`numpy.ndarray`
            Updated auxiliary model vector
        xupdate : :obj:`float`
            Norm of the update

        """
        # store old vector
        if self.preallocate:
            self.xold[:] = x[:]
        else:
            xold = array_copy(x)

        # compute residual
        if not self.preallocate:
            res: NDArray = self.y - self.Opmatvec(z)
        else:
            self.ncp.subtract(self.y, self.Opmatvec(z), out=self.res)

        if self.monitorres:
            self.normres = array_vector_norm(self.res if self.preallocate else res)
            if self.normres > self.normresold:
                msg = (
                    f"FISTA stopped at iteration {self.iiter} due to "
                    "residual increasing, consider modifying "
                    "eps and/or alpha..."
                )
                raise ValueError(msg)
            else:
                self.normresold = self.normres

        # compute gradient and update inverted model
        if not self.preallocate:
            grad: NDArray = self.alpha * (self.Oprmatvec(res))
            x_unthesh: NDArray = z + grad
        else:
            self.ncp.multiply(
                self.Oprmatvec(self.res),
                self.alpha,
                out=self.grad,
            )
            self.ncp.add(
                z,
                self.grad,
                out=self.x_unthesh,
            )

        # apply SOp.H to current x
        if self.SOp is not None:
            if self.preallocate:
                self.SOpx_unthesh[:] = self.SOprmatvec(self.x_unthesh)
            else:
                SOpx_unthesh = self.SOprmatvec(x_unthesh)

        # threshold current solution or current solution projected onto SOp.H space
        if self.SOp is None:
            x_unthesh_or_SOpx_unthesh = (
                self.x_unthesh if self.preallocate else x_unthesh
            )
        else:
            x_unthesh_or_SOpx_unthesh = (
                self.SOpx_unthesh if self.preallocate else SOpx_unthesh
            )
        x_thresh = self._threshold_coefficients(x_unthesh_or_SOpx_unthesh)

        # apply SOp to thresholded x
        if self.SOp is not None:
            x = self.SOpmatvec(x_thresh)
        else:
            x = x_thresh

        # update auxiliary coefficients
        told = self.t
        self.t = (1.0 + sqrt(1.0 + 4.0 * self.t**2)) / 2.0

        # model update
        if not self.preallocate:
            z = x + ((told - 1.0) / self.t) * (x - xold)
        else:
            self.ncp.subtract(
                x,
                self.xold,
                out=self.xold,
            )
            self.ncp.multiply(self.xold, ((told - 1.0) / self.t), out=z)
            self.ncp.add(x, z, out=z)

        # check model update
        if not self.preallocate:
            xupdate = array_vector_norm(x - xold)
        else:
            # note that x - xold has been already computed as part of the
            # intermediate calculation of x in model update step
            xupdate = array_vector_norm(self.xold)

        # cost functions
        if not self.preallocate:
            res = self.y - self.Opmatvec(x)
        else:
            self.ncp.subtract(self.y, self.Opmatvec(x), out=self.res)
        costdata = 0.5 * array_vector_norm(self.res if self.preallocate else res) ** 2
        costreg = self._regularization_cost(x_thresh)
        self.cost.append(float(costdata + costreg))

        self.iiter += 1
        if show:
            self._print_step(x, costdata, costreg, xupdate)
        return x, z, xupdate

    def run(
        self,
        x: NDArray,
        niter: int | None = None,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
    ) -> NDArray:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of CG
        niter : :obj:`int`, optional
            Number of iterations. Can be set to ``None`` if already
            provided in the setup call
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        z = array_copy(x)
        xupdate = np.inf
        niter = self.niter if niter is None else niter
        if niter is None:
            msg = "`niter` must not be None"
            raise ValueError(msg)
        while self.iiter < niter and (
            xupdate > self.tol or (self.adaptive and self.iiter == 1)
        ):
            showstep = (
                True
                if show
                and (
                    self.iiter < itershow[0]
                    or niter - self.iiter < itershow[1]
                    or self.iiter % itershow[2] == 0
                )
                else False
            )
            x, z, xupdate = self.step(x, z, showstep)
            self.callback(x)
            # check if any callback has raised a stop flag
            stop = _callback_stop(self.callbacks)
            if stop:
                break
        if xupdate <= self.tol:
            logger.warning("Update smaller that tolerance for iteration %d", self.iiter)
        return x


@xp_capabilities(
    np_only=True,
    reason="delegates to external spgl1.spgl1 solver",
)
class SPGL1(Solver):
    r"""Spectral Projected-Gradient for L1 norm.

    Solve a constrained system of equations given the operator ``Op``
    and a sparsifying transform ``SOp`` aiming to retrieve a model that
    is sparse in the sparsifying domain.

    This is a simple wrapper to :py:func:`spgl1.spgl1`
    which is a porting of the well-known
    `SPGL1 <https://www.cs.ubc.ca/~mpf/spgl1/>`_ MATLAB solver into Python.
    In order to be able to use this solver you need to have installed the
    ``spgl1`` library.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert of size :math:`[N \times M]`.

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.

    Raises
    ------
    ModuleNotFoundError
        If the ``spgl1`` library is not installed

    Notes
    -----
    Solve different variations of sparsity-promoting inverse problem by
    imposing sparsity in the retrieved model [1]_.

    The first problem is called *basis pursuit denoise (BPDN)* and
    its cost function is

        .. math::
            \|\mathbf{x}\|_1 \quad  \text{subject to} \quad
            \left\|\mathbf{Op}\,\mathbf{S}^H\mathbf{x}-\mathbf{y}\right\|_2^2
            \leq \sigma,

    while the second problem is the *ℓ₁-regularized least-squares or LASSO*
    problem and its cost function is

        .. math::
            \left\|\mathbf{Op}\,\mathbf{S}^H\mathbf{x}-\mathbf{y}\right\|_2^2
            \quad \text{subject to} \quad  \|\mathbf{x}\|_1  \leq \tau

    .. [1] van den Berg E., Friedlander M.P., "Probing the Pareto frontier
       for basis pursuit solutions", SIAM J. on Scientific Computing,
       vol. 31(2), pp. 890-912. 2008.

    """

    def _print_setup(self, xcomplex: bool = False) -> None:
        self._print_solver()
        strprec = f"SOp={self.SOp}"
        strreg = f"tau={self.tau}     sigma={self.sigma}"
        print(strprec)
        print(strreg)
        print("-" * 80)

    def _print_finalize(self) -> None:
        print(f"\nTotal time (s) = {self.telapsed:.2f}")
        print("-" * 80 + "\n")

    def memory_usage(
        self,
        show: bool = False,
        unit: Tmemunit = "B",
    ) -> float:
        msg = "memory_usage is not available for SPGL1 as memory is allocated by the external spgl1 library"
        raise NotImplementedError(msg)

    def setup(
        self,
        y: NDArray,
        SOp: LinearOperator | None = None,
        tau: int = 0,
        sigma: int = 0,
        show: bool = False,
    ) -> None:
        r"""Setup solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        SOp : :obj:`pylops.LinearOperator`, optional
            Sparsifying transform
        tau : :obj:`float`, optional
            Non-negative LASSO scalar. If different from ``0``,
            SPGL1 will solve LASSO problem
        sigma : :obj:`list`, optional
            BPDN scalar. If different from ``0``,
            SPGL1 will solve BPDN problem
        show : :obj:`bool`, optional
            Display setup log

        """
        if spgl1_message is not None:
            raise ModuleNotFoundError(spgl1_message)

        self.y = y
        self.SOp = SOp
        self.tau = tau
        self.sigma = sigma
        self.ncp = get_array_module(y)

        # print setup
        if show:
            self._print_setup()

    def step(self) -> None:
        msg = (
            "SPGL1 uses as default the spgl1.spgl1"
            "solver, therefore the step method is not "
            " implemented. Use directly run or solve."
        )
        raise NotImplementedError(msg)

    def run(
        self,
        x: NDArray,
        show: bool = False,
        **kwargs_spgl1,
    ) -> tuple[NDArray, NDArray, dict[str, Any]]:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of the solver.
            If ``None``, x is assumed to be a zero vector
        show : :obj:`bool`, optional
            Display iterations log
        **kwargs_spgl1
            Arbitrary keyword arguments for
            :py:func:`spgl1.spgl1` solver

        Returns
        -------
        xinv : :obj:`numpy.ndarray`
            Inverted model in original domain.
        pinv : :obj:`numpy.ndarray`
            Inverted model in sparse domain.
        info : :obj:`dict`
            Dictionary with the following information:

            - ``tau``, final value of tau (see sigma above)

            - ``rnorm``, two-norm of the optimal residual

            - ``rgap``, relative duality gap (an optimality measure)

            - ``gnorm``, Lagrange multiplier of (LASSO)

            - ``stat``, final status of solver
               * ``1``: found a BPDN solution,
               * ``2``: found a BP solution; exit based on small gradient,
               * ``3``: found a BP solution; exit based on small residual,
               * ``4``: found a LASSO solution,
               * ``5``: error, too many iterations,
               * ``6``: error, linesearch failed,
               * ``7``: error, found suboptimal BP solution,
               * ``8``: error, too many matrix-vector products.

            - ``niters``, number of iterations

            - ``nProdA``, number of multiplications with A

            - ``nProdAt``, number of multiplications with A'

            - ``n_newton``, number of Newton steps

            - ``time_project``, projection time (seconds)

            - ``time_matprod``, matrix-vector multiplications time (seconds)

            - ``time_total``, total solution time (seconds)

            - ``niters_lsqr``, number of lsqr iterations (if ``subspace_min=True``)

            - ``xnorm1``, L1-norm model solution history through iterations

            - ``rnorm2``, L2-norm residual history through iterations

            - ``lambdaa``, Lagrange multiplier history through iterations

        """
        pinv, _, _, info = ext_spgl1(
            self.Op if self.SOp is None else self.Op @ self.SOp.H,
            self.y,
            tau=self.tau,
            sigma=self.sigma,
            x0=x,
            **kwargs_spgl1,
        )

        xinv = pinv.copy() if self.SOp is None else self.SOp.rmatvec(pinv)
        return xinv, pinv, info

    def solve(
        self,
        y: NDArray,
        x0: NDArray | None = None,
        SOp: LinearOperator | None = None,
        tau: float = 0.0,
        sigma: float = 0,
        show: bool = False,
        **kwargs_spgl1,
    ) -> tuple[NDArray, NDArray, dict[str, Any]]:
        r"""Run entire solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        x0 : :obj:`numpy.ndarray`, optional
            Initial guess
        SOp : :obj:`pylops.LinearOperator`, optional
            Sparsifying transform
        tau : :obj:`float`, optional
            Non-negative LASSO scalar. If different from ``0``,
            SPGL1 will solve LASSO problem
        sigma : :obj:`list`, optional
            BPDN scalar. If different from ``0``,
            SPGL1 will solve BPDN problem
        show : :obj:`bool`, optional
            Display log
        **kwargs_spgl1
            Arbitrary keyword arguments for
            :py:func:`spgl1.spgl1` solver

        Returns
        -------
        xinv : :obj:`numpy.ndarray`
            Inverted model in original domain.
        pinv : :obj:`numpy.ndarray`
            Inverted model in sparse domain.
        info : :obj:`dict`
            Dictionary with the following information:

            - ``tau``, final value of tau (see sigma above)

            - ``rnorm``, two-norm of the optimal residual

            - ``rgap``, relative duality gap (an optimality measure)

            - ``gnorm``, Lagrange multiplier of (LASSO)

            - ``stat``, final status of solver
               * ``1``: found a BPDN solution,
               * ``2``: found a BP solution; exit based on small gradient,
               * ``3``: found a BP solution; exit based on small residual,
               * ``4``: found a LASSO solution,
               * ``5``: error, too many iterations,
               * ``6``: error, linesearch failed,
               * ``7``: error, found suboptimal BP solution,
               * ``8``: error, too many matrix-vector products.

            - ``niters``, number of iterations

            - ``nProdA``, number of multiplications with A

            - ``nProdAt``, number of multiplications with A'

            - ``n_newton``, number of Newton steps

            - ``time_project``, projection time (seconds)

            - ``time_matprod``, matrix-vector multiplications time (seconds)

            - ``time_total``, total solution time (seconds)

            - ``niters_lsqr``, number of lsqr iterations (if ``subspace_min=True``)

            - ``xnorm1``, L1-norm model solution history through iterations

            - ``rnorm2``, L2-norm residual history through iterations

            - ``lambdaa``, Lagrange multiplier history through iterations

        """
        self.setup(y=y, SOp=SOp, tau=tau, sigma=sigma, show=show)
        xinv, pinv, info = self.run(x0, show=show, **kwargs_spgl1)
        self.finalize(show)
        return xinv, pinv, info


@xp_capabilities(
    jax_jit=False,
    allow_dask_compute=False,
    reason="eager Python control flow; routes non-numpy backends through PyLops CGLS",
)
class SplitBregman(Solver):
    r"""Split Bregman for mixed L2-L1 norms.

    Solve an unconstrained system of equations with mixed :math:`L_2` and :math:`L_1`
    regularization terms given the operator ``Op``, a list of :math:`L_1`
    regularization terms ``RegsL1``, and an optional list of :math:`L_2`
    regularization terms ``RegsL2``.

    Parameters
    ----------
    Op : :obj:`pylops.LinearOperator`
        Operator to invert

    Attributes
    ----------
    ncp : :obj:`module`
        Array module used by the solver (obtained via
        :func:`pylops.utils.backend.get_array_module`).
        Available only after ``setup`` is called.
    can_preallocate : :obj:`bool`
        Whether the input data supports in-place preallocation (``False`` for
        JAX arrays or when ``PYLOPS_ARRAY_API=1``).
    nregsL1 : :obj:`int`
        Number of L1 regularization terms.
    b : :obj:`list`
        Bregman variables (one per :math:`L_1` regularization term).
    d : :obj:`list`
        Split variables obtained by shrinkage (one per :math:`L_1`
        regularization term).
    nregsL2 : :obj:`int`
        Number of L2 regularization terms.
    Regs : :obj:`list`
        List of L1 and L2 regularization terms.
    epsRs : :obj:`list`
        List of L1 and L2 regularization dampings.
    threshRL1s : :obj:`list`
        List of thresholds of the shrinkage steps (one per :math:`L_1`
        regularization term).
    cost : :obj:`numpy.ndarray`, optional
        History of cost function (including regularization term).
    iiter : :obj:`int`
        Current iteration number. Available only after
        ``setup`` is called and updated at each call to ``step``.

    Notes
    -----
    Solve the following system of unconstrained, regularized equations
    given the operator :math:`\mathbf{Op}` and a set of mixed norm
    (:math:`L_2` and :math:`L_1`)
    regularization terms :math:`\mathbf{R}_{2,i}` and
    :math:`\mathbf{R}_{1,i}`, respectively:

    .. math::
        J = \frac{\mu}{2} \|\textbf{y} - \textbf{Op}\,\textbf{x} \|_2^2 +
        \frac{1}{2}\sum_i \epsilon_{\mathbf{R}_{2,i}} \|\mathbf{y}_{\mathbf{R}_{2,i}} -
        \mathbf{R}_{2,i} \textbf{x} \|_2^2 +
        \sum_i \epsilon_{\mathbf{R}_{1,i}}^2 \| \mathbf{R}_{1,i} \textbf{x} \|_1

    where :math:`\mu` is the reconstruction damping, :math:`\epsilon_{\mathbf{R}_{2,i}}`
    are the damping factors used to weight the different :math:`L_2` regularization
    terms of the cost function and :math:`\epsilon_{\mathbf{R}_{1,i}}`
    are the damping factors of the different :math:`L_1` regularization
    terms of the cost function. Note that the effective weight of each
    :math:`L_1` regularization term is :math:`\epsilon_{\mathbf{R}_{1,i}}^2`.

    The generalized Split-Bregman algorithm [1]_ is used to solve such cost
    function: the algorithm is composed of a sequence of unconstrained
    inverse problems and Bregman updates.

    The original system of equations is initially converted into a constrained
    problem:

    .. math::
        J = \frac{\mu}{2} \|\textbf{y} - \textbf{Op}\,\textbf{x}\|_2^2 +
        \frac{1}{2}\sum_i \epsilon_{\mathbf{R}_{2,i}} \|\mathbf{y}_{\mathbf{R}_{2,i}} -
        \mathbf{R}_{2,i} \textbf{x}\|_2^2 +
        \sum_i \epsilon_{\mathbf{R}_{1,i}}^2 \| \textbf{d}_i \|_1 \quad \text{subject to} \quad
        \textbf{d}_i = \mathbf{R}_{1,i} \textbf{x} \quad \forall i

    and solved as follows:

    .. math::
        \begin{aligned}
        (\textbf{x}^{k+1}, \textbf{d}_i^{k+1}) = \operatorname*{arg\,min}_{\mathbf{x}, \mathbf{d}_i}
        \; & \frac{\mu}{2} \|\textbf{y} - \textbf{Op}\,\textbf{x}\|_2^2 \\
        & + \frac{1}{2}\sum_i \epsilon_{\mathbf{R}_{2,i}} \|\mathbf{y}_{\mathbf{R}_{2,i}} -
        \mathbf{R}_{2,i} \textbf{x}\|_2^2 \\
        & + \frac{1}{2}\sum_i \lambda_{\mathbf{R}_{1,i}} \|\textbf{d}_i -
        \mathbf{R}_{1,i} \textbf{x} - \textbf{b}_i^k\|_2^2 \\
        & + \sum_i \epsilon_{\mathbf{R}_{1,i}}^2 \| \textbf{d}_i \|_1
        \end{aligned}

    .. math::
        \textbf{b}_i^{k+1}=\textbf{b}_i^k +
        \tau (\mathbf{R}_{1,i} \textbf{x}^{k+1} - \textbf{d}_i^{k+1})

    where :math:`\textbf{d}_i` are the split variables, :math:`\textbf{b}_i`
    are the Bregman variables, :math:`\lambda_{\mathbf{R}_{1,i}}` are the
    weights of the splitting terms, and :math:`\tau` is a scaling factor of the
    Bregman update (:math:`\tau=1` in the original algorithm [1]_). The
    weights :math:`\lambda_{\mathbf{R}_{1,i}}` do not change the solution of
    the problem, but affect the conditioning of the
    :math:`\textbf{x}`-subproblem and the convergence speed of the algorithm.
    When not provided, :math:`\lambda_{\mathbf{R}_{1,i}} =
    \epsilon_{\mathbf{R}_{1,i}}`.

    The first step is solved by alternating ``niter_inner`` times the
    minimization over :math:`\textbf{x}` and over :math:`\textbf{d}_i`. The
    :math:`\textbf{x}`-subproblem is an :math:`L_2`-regularized least-squares
    problem, solved with :py:func:`scipy.sparse.linalg.lsqr`
    (``engine="scipy"`` and NumPy arrays) or with
    :py:func:`pylops.optimization.solver.cgls` (``engine="pylops"``, or
    any other array type, e.g., CuPy or JAX arrays). The
    :math:`\textbf{d}_i`-subproblems are solved in closed form by soft
    thresholding :math:`\mathbf{R}_{1,i} \textbf{x}^{k+1} + \textbf{b}_i^k`
    with threshold :math:`\epsilon_{\mathbf{R}_{1,i}}^2 /
    \lambda_{\mathbf{R}_{1,i}}`. The entire
    procedure is repeated ``niter_outer`` times, or until the norm of the
    difference between the models of two subsequent outer iterations is
    smaller than ``tol``.

    .. [1] Goldstein T. and Osher S., "The Split Bregman Method for
       L1-Regularized Problems", SIAM J. on Scientific Computing, vol. 2(2),
       pp. 323-343. 2008.

    """

    def _print_setup(self, xcomplex: bool = False) -> None:
        self._print_solver(nbar=65)

        strpar = (
            f"niter_outer = {self.niter_outer:3d}     niter_inner = {self.niter_inner:3d}   tol = {self.tol:2.2e}\n"
            f"mu = {self.mu:2.2e}         epsL1 = {self.epsRL1s}\t  epsL2 = {self.epsRL2s}\n"
            f"lambdaL1 = {self.lambdaRL1s}"
        )
        print(strpar)
        print("-" * 65)
        if not xcomplex:
            head1 = "    Itn       x[0]           r2norm           r12norm"
        else:
            head1 = "    Itn          x[0]            r2norm           r12norm"
        print(head1)

    def _print_step(self, x: NDArray) -> None:
        is_c = array_namespace(x).isdtype(x.dtype, "complex floating")
        strx = f"{complex(x[0]):1.2e}   " if is_c else f"{float(x[0]):11.4e}      "
        str1 = f"{self.iiter:6g}    " + strx
        str2 = f"{float(self.costdata):10.3e}        {float(self.costtot):9.3e}"
        print(str1 + str2)

    def memory_usage(
        self,
        nopRegsL1: tuple[int] | None = None,
        nopRegsL2: tuple[int] | None = None,
        show: bool = False,
        unit: Tmemunit = "B",
    ) -> float:
        """Compute memory usage of the solver

        .. note:: The memory usage is computed assuming that
        ``engine="pylops"`` is used. When ``engine="scipy"`` is
        used instead, :func:`scipy.sparse.linalg.lsqr` may consume
        more memory.

        Parameters
        ----------
        nopRegsL1 : :obj:`tuple`, optional
            Number of data elements of ``RegsL1`` operators
        nopRegsL2 : :obj:`tuple`, optional
            Number of data elements of ``RegsL2`` operators
        show : :obj:`bool`, optional
            Display memory usage
        unit: :obj:`str`, optional
            Unit used to display memory usage (
            ``B``, ``KB``, ``MB`` or ``GB``)

        Returns
        -------
        memuse : :obj:`float`
            Memory usage in bytes

        """
        # Convert nopRegsL1 and nopRegsL2 if None
        if nopRegsL1 is None:
            nopRegsL1 = 0
        if nopRegsL2 is None:
            nopRegsL2 = 0

        # Get number of bytes of dtype used in the solver
        nbytes = np.dtype(self.Op.dtype).itemsize

        # Setup: x0 - y - b, d (L1 regularization) - dataregsL2
        memuse = (
            self.Op.shape[1]
            + self.Op.shape[0]
            + 2 * np.sum(nopRegsL1)
            + np.sum(nopRegsL2)
        ) * nbytes

        # Step (additional variables to those in setup): d - b temporaries
        # passed as L1 regularization data (only if preallocate=False)
        memuse += np.sum(nopRegsL1) * nbytes

        # Inner solver (CGLS on stacked system: regularized_inversion works
        # on its own copy of the stacked data)
        ndatatot = self.Op.shape[0] + np.sum(nopRegsL1) + np.sum(nopRegsL2)
        memuse += (5 * self.Op.shape[1] + 3 * ndatatot) * nbytes

        if show:
            print(
                f"Split-Bregman predicted memory usage: {memuse / _units[unit]:.2f} {unit}"
            )

        return memuse

    def setup(
        self,
        y: NDArray,
        RegsL1: list[LinearOperator],
        x0: NDArray | None = None,
        niter_outer: int = 3,
        niter_inner: int = 5,
        RegsL2: list[LinearOperator] | None = None,
        dataregsL2: Sequence[NDArray] | None = None,
        mu: float = 1.0,
        epsRL1s: SamplingLike | None = None,
        epsRL2s: SamplingLike | None = None,
        lambdaRL1s: SamplingLike | None = None,
        tol: float = 1e-10,
        tau: float = 1.0,
        restart: bool = False,
        preallocate: bool = False,
        show: bool = False,
    ) -> NDArray:
        r"""Setup solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        RegsL1 : :obj:`list`
            :math:`L_1` regularization operators
        x0 : :obj:`numpy.ndarray`, optional
            Initial guess of size :math:`[M \times 1]`. If ``None``, initialize
            internally as zero vector
        niter_outer : :obj:`int`, optional
            Number of iterations of outer loop
        niter_inner : :obj:`int`, optional
            Number of iterations of inner loop of first step of the Split Bregman
            algorithm. A small number of iterations is generally sufficient and
            for many applications optimal efficiency is obtained when only one
            iteration is performed.
        RegsL2 : :obj:`list`, optional
            Additional :math:`L_2` regularization operators
            (if ``None``, :math:`L_2` regularization is not added to the problem)
        dataregsL2 : :obj:`list`, optional
            :math:`L_2` Regularization data (must have the same number of elements
            of ``RegsL2`` or equal to ``None`` to use a zero data for every
            regularization operator in ``RegsL2``)
        mu : :obj:`float`, optional
            Data term damping
        epsRL1s : :obj:`list`
            :math:`L_1` Regularization dampings (must have the same number of elements
            as ``RegsL1``). Note that the effective weight of each :math:`L_1`
            regularization term in the cost function is ``epsRL1s[i]**2``
        epsRL2s : :obj:`list`
            :math:`L_2` Regularization dampings (must have the same number of elements
            as ``RegsL2``)
        lambdaRL1s : :obj:`list`, optional
            .. versionadded:: 2.9.0

            Weights of the splitting terms (must have the same number of
            elements as ``RegsL1``). They do not change the solution of the
            problem, but affect the convergence speed of the algorithm. If
            ``None``, they are set equal to ``epsRL1s``
        tol : :obj:`float`, optional
            Tolerance. Stop outer iterations if difference between inverted model
            at subsequent iterations is smaller than ``tol``
        tau : :obj:`float`, optional
            Scaling factor in the Bregman update (must be close to 1)
        restart : :obj:`bool`, optional
            Initialize the unconstrained inverse problem in inner loop with
            the initial guess (``True``) or with the last estimate (``False``).
            Note that when this is set to ``True``, the ``x0`` provided in the setup will
            be used in all iterations.
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display setup log

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Initial guess of size :math:`[M \times 1]`

        """
        self.y = y
        self.RegsL1 = RegsL1
        self.niter_outer = niter_outer
        self.niter_inner = niter_inner
        self.RegsL2 = RegsL2
        self.dataregsL2 = list(dataregsL2) if dataregsL2 is not None else []
        self.mu = mu
        self.epsRL1s = list(epsRL1s) if epsRL1s is not None else []
        self.epsRL2s = list(epsRL2s) if epsRL2s is not None else []
        self.lambdaRL1s = list(lambdaRL1s) if lambdaRL1s is not None else self.epsRL1s
        self.tol = tol
        self.tau = tau
        self.restart = restart

        self.ncp = get_array_module(y)
        self.can_preallocate = supports_preallocate(y)
        self._setpreallocate(preallocate)

        # L1 regularizations
        self.nregsL1 = len(RegsL1)
        if lambdaRL1s is not None:
            if len(self.lambdaRL1s) != self.nregsL1:
                msg = (
                    f"lambdaRL1s must have the same number of elements as RegsL1 "
                    f"({len(self.lambdaRL1s)} != {self.nregsL1})"
                )
                raise ValueError(msg)
            if any(lambdaRL1 <= 0 for lambdaRL1 in self.lambdaRL1s):
                msg = "lambdaRL1s must be strictly positive"
                raise ValueError(msg)
        self.threshRL1s = [
            epsRL1 * (epsRL1 / lambdaRL1)
            for epsRL1, lambdaRL1 in zip(self.epsRL1s, self.lambdaRL1s, strict=True)
        ]
        self.b = [
            array_zeros(y, int(RegL1.shape[0]), dtype=self.Op.dtype) for RegL1 in RegsL1
        ]
        self.d = [
            array_zeros(y, int(RegL1.shape[0]), dtype=self.Op.dtype) for RegL1 in RegsL1
        ]

        # L2 regularizations
        self.nregsL2 = 0 if RegsL2 is None else len(RegsL2)
        if self.nregsL2 > 0 and RegsL2 is not None:
            self.Regs = RegsL2 + RegsL1
            if dataregsL2 is None:
                self.dataregsL2 = [
                    array_zeros(y, int(Reg.shape[0]), dtype=self.Op.dtype)
                    for Reg in RegsL2
                ]
        else:
            self.Regs = RegsL1
            self.dataregsL2 = []

        # Rescale dampings
        self.epsRs: list[float] = []
        if epsRL2s is not None:
            self.epsRs += [
                sqrt(epsRL2s[ireg] / 2) / sqrt(mu / 2) for ireg in range(self.nregsL2)
            ]
        self.epsRs += [
            sqrt(lambdaRL1 / 2) / sqrt(mu / 2) for lambdaRL1 in self.lambdaRL1s
        ]

        self.x0 = x0
        x = (
            array_zeros(y, int(self.Op.shape[1]), dtype=self.Op.dtype)
            if x0 is None
            else x0
        )

        # create variables to track the residual norm and iterations
        self.cost: list[float] = []
        self.iiter = 0

        if show:
            self._print_setup(array_namespace(x).isdtype(x.dtype, "complex floating"))
        return x

    def step(
        self,
        x: NDArray,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        show_inner: bool = False,
        **kwargs_solver,
    ) -> NDArray:
        r"""Run one step of solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by a step of Split Bregman
        engine : :obj:`str`, optional
            Solver used for the :math:`\mathbf{x}`-subproblem of the Split
            Bregman algorithm: ``scipy`` for :py:func:`scipy.sparse.linalg.lsqr`
            or ``pylops`` for :py:func:`pylops.optimization.solver.cgls`.
            Note that :py:func:`pylops.optimization.solver.cgls` is always
            used when ``y`` is not a NumPy array (e.g., CuPy or JAX array)
        show : :obj:`bool`, optional
            Display iteration log
        show_inner : :obj:`bool`, optional
            Display iteration logs of the solver of the :math:`\mathbf{x}`-subproblem
        **kwargs_solver
            Arbitrary keyword arguments for the solver of the
            :math:`\mathbf{x}`-subproblem of the Split Bregman algorithm
            (:py:func:`scipy.sparse.linalg.lsqr` or
            :py:func:`pylops.optimization.solver.cgls`, see ``engine``).

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Updated model vector

        """
        # add preallocate to keywords of solver
        if self.preallocate and (
            engine == "pylops" or not is_numpy_namespace(self.ncp)
        ):
            kwargs_solver["preallocate"] = True

        for _ in range(self.niter_inner):
            # regularized problem
            if not self.preallocate:
                dataregs = self.dataregsL2 + [
                    self.d[ireg] - self.b[ireg] for ireg in range(self.nregsL1)
                ]
            else:
                for ireg in range(self.nregsL1):
                    self.ncp.subtract(self.d[ireg], self.b[ireg], out=self.d[ireg])
                dataregs = self.dataregsL2 + [
                    self.d[ireg] for ireg in range(self.nregsL1)
                ]
            x = regularized_inversion(
                self.Op,
                self.y,
                self.Regs,
                dataregs=dataregs,
                epsRs=self.epsRs,
                x0=self.x0 if self.restart else x,
                show=show_inner,
                engine=engine,
                **kwargs_solver,
            )[0]
            # shrinkage
            if not self.preallocate:
                for ireg in range(self.nregsL1):
                    self.d[ireg] = _softthreshold(
                        self.RegsL1[ireg].matvec(x) + self.b[ireg],
                        self.threshRL1s[ireg],
                    )
            else:
                for ireg in range(self.nregsL1):
                    self.ncp.add(
                        self.RegsL1[ireg].matvec(x), self.b[ireg], out=self.d[ireg]
                    )
                    self.d[ireg] = _softthreshold(self.d[ireg], self.threshRL1s[ireg])

        # Bregman update
        for ireg in range(self.nregsL1):
            self.b[ireg] = self.b[ireg] + self.tau * (
                self.RegsL1[ireg].matvec(x) - self.d[ireg]
            )

        # compute residual norms
        self.costdata = (
            self.mu / 2.0 * array_vector_norm(self.y - self.Op.matvec(x)) ** 2
        )
        self.costregL2 = (
            0
            if self.RegsL2 is None
            else [
                epsRL2 / 2.0 * array_vector_norm(dataregL2 - RegL2.matvec(x)) ** 2
                for epsRL2, RegL2, dataregL2 in zip(
                    self.epsRL2s, self.RegsL2, self.dataregsL2, strict=True
                )
            ]
        )
        self.costregL1 = [
            epsRL1**2 * array_vector_norm(RegL1.matvec(x), order=1)
            for epsRL1, RegL1 in zip(self.epsRL1s, self.RegsL1, strict=True)
        ]
        reg_l2_sum = (
            self.costregL2
            if isinstance(self.costregL2, (int, float))
            else sum(self.costregL2)
        )
        self.costtot = self.costdata + reg_l2_sum + sum(self.costregL1)

        # update history parameters
        self.iiter += 1
        self.cost.append(float(self.costtot))
        if show:
            self._print_step(x)
        return x

    def run(
        self,
        x: NDArray,
        engine: Tsolverengine = "scipy",
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
        show_inner: bool = False,
        **kwargs_lsqr,
    ) -> NDArray:
        r"""Run solver

        Parameters
        ----------
        x : :obj:`numpy.ndarray`
            Current model vector to be updated by multiple steps of Split Bregman
        engine : :obj:`str`, optional
            Solver used for the :math:`\mathbf{x}`-subproblem of the Split
            Bregman algorithm: ``scipy`` for :py:func:`scipy.sparse.linalg.lsqr`
            or ``pylops`` for :py:func:`pylops.optimization.solver.cgls`.
            Note that :py:func:`pylops.optimization.solver.cgls` is always
            used when ``y`` is not a NumPy array (e.g., CuPy or JAX array)
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.
        show_inner : :obj:`bool`, optional
            Display iteration logs of the solver of the :math:`\mathbf{x}`-subproblem
        **kwargs_lsqr
            Arbitrary keyword arguments for the solver of the
            :math:`\mathbf{x}`-subproblem of the Split Bregman algorithm
            (:py:func:`scipy.sparse.linalg.lsqr` or
            :py:func:`pylops.optimization.solver.cgls`, see ``engine``).

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        xupdate = np.inf
        while xupdate > self.tol and self.iiter < self.niter_outer:
            xold = array_copy(x)
            showstep = (
                True
                if show
                and (
                    self.iiter < itershow[0]
                    or self.niter_outer - self.iiter < itershow[1]
                    or self.iiter % itershow[2] == 0
                )
                else False
            )
            x = self.step(x, engine, showstep, show_inner, **kwargs_lsqr)
            xupdate = array_vector_norm(x - xold)
            self.callback(x)
            # check if any callback has raised a stop flag
            stop = _callback_stop(self.callbacks)
            if stop:
                break
        return x

    def finalize(self, show: bool = False) -> NDArray:
        r"""Finalize solver

        Parameters
        ----------
        show : :obj:`bool`, optional
            Display finalize log

        Returns
        -------
        xfin : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`

        """
        self.tend = time.time()
        self.telapsed = self.tend - self.tstart
        self.cost = np.array(self.cost)

        if show:
            self._print_finalize(nbar=65)

    def solve(
        self,
        y: NDArray,
        RegsL1: list[LinearOperator],
        x0: NDArray | None = None,
        niter_outer: int = 3,
        niter_inner: int = 5,
        RegsL2: list[LinearOperator] | None = None,
        dataregsL2: list[NDArray] | None = None,
        mu: float = 1.0,
        epsRL1s: SamplingLike | None = None,
        epsRL2s: SamplingLike | None = None,
        lambdaRL1s: SamplingLike | None = None,
        tol: float = 1e-10,
        tau: float = 1.0,
        restart: bool = False,
        engine: Tsolverengine = "scipy",
        preallocate: bool = False,
        show: bool = False,
        itershow: tuple[int, int, int] = (10, 10, 10),
        show_inner: bool = False,
        kwargs_solver: dict | None = None,
        **kwargs,
    ) -> tuple[NDArray, int, NDArray]:
        r"""Run entire solver

        Parameters
        ----------
        y : :obj:`numpy.ndarray`
            Data of size :math:`[N \times 1]`
        RegsL1 : :obj:`list`
            :math:`L_1` regularization operators
        x0 : :obj:`numpy.ndarray`, optional
            Initial guess of size :math:`[M \times 1]`. If ``None``, initialize
            internally as zero vector
        niter_outer : :obj:`int`, optional
            Number of iterations of outer loop
        niter_inner : :obj:`int`, optional
            Number of iterations of inner loop of first step of the Split Bregman
            algorithm. A small number of iterations is generally sufficient and
            for many applications optimal efficiency is obtained when only one
            iteration is performed.
        RegsL2 : :obj:`list`, optional
            Additional :math:`L_2` regularization operators
            (if ``None``, :math:`L_2` regularization is not added to the problem)
        dataregsL2 : :obj:`list`, optional
            :math:`L_2` Regularization data (must have the same number of elements
            of ``RegsL2`` or equal to ``None`` to use a zero data for every
            regularization operator in ``RegsL2``)
        mu : :obj:`float`, optional
            Data term damping
        epsRL1s : :obj:`list`
            :math:`L_1` Regularization dampings (must have the same number of elements
            as ``RegsL1``). Note that the effective weight of each :math:`L_1`
            regularization term in the cost function is ``epsRL1s[i]**2``
        epsRL2s : :obj:`list`
            :math:`L_2` Regularization dampings (must have the same number of elements
            as ``RegsL2``)
        lambdaRL1s : :obj:`list`, optional
            .. versionadded:: 2.9.0

            Weights of the splitting terms (must have the same number of
            elements as ``RegsL1``). They do not change the solution of the
            problem, but affect the convergence speed of the algorithm. If
            ``None``, they are set equal to ``epsRL1s``
        tol : :obj:`float`, optional
            Tolerance. Stop outer iterations if difference between inverted model
            at subsequent iterations is smaller than ``tol``
        tau : :obj:`float`, optional
            Scaling factor in the Bregman update (must be close to 1)
        restart : :obj:`bool`, optional
            Initialize the unconstrained inverse problem in inner loop with
            the initial guess (``True``) or with the last estimate (``False``).
            Note that when this is set to ``True``, the ``x0`` provided in the setup will
            be used in all iterations.
        engine : :obj:`str`, optional
            Solver used for the :math:`\mathbf{x}`-subproblem of the Split
            Bregman algorithm: ``scipy`` for :py:func:`scipy.sparse.linalg.lsqr`
            or ``pylops`` for :py:func:`pylops.optimization.solver.cgls`.
            Note that :py:func:`pylops.optimization.solver.cgls` is always
            used when ``y`` is not a NumPy array (e.g., CuPy or JAX array)
        preallocate : :obj:`bool`, optional
            .. versionadded:: 2.6.0

            Pre-allocate all variables used by the solver. Note that if ``y``
            is a JAX array, this option is ignored and variables are not
            pre-allocated since JAX does not support in-place operations.
        show : :obj:`bool`, optional
            Display logs
        itershow : :obj:`tuple`, optional
            Display set log for the first N1 steps, last N2 steps,
            and every N3 steps in between where N1, N2, N3 are the
            three element of the list.
        show_inner : :obj:`bool`, optional
            Display iteration logs of the solver of the :math:`\mathbf{x}`-subproblem
        kwargs_solver : :obj:`dict`, optional
            .. versionadded:: 2.9.0

            Keyword arguments for the solver of the
            :math:`\mathbf{x}`-subproblem (:py:func:`scipy.sparse.linalg.lsqr` or
            :py:func:`pylops.optimization.solver.cgls`, see ``engine``).
            Entries override duplicate values in ``**kwargs``.
        **kwargs
            *Deprecated*, will be removed in v3.0.0. Simply kept for
            back-compatibility with previous implementation.

            Another way to pass keyword arguments to the solver of the
            :math:`\mathbf{x}`-subproblem.

        Returns
        -------
        x : :obj:`numpy.ndarray`
            Estimated model of size :math:`[M \times 1]`
        iiter : :obj:`int`
            Iteration number of outer loop upon termination
        cost : :obj:`numpy.ndarray`
            History of cost function (including regularization terms)

        """
        x = self.setup(
            y,
            RegsL1,
            x0=x0,
            niter_outer=niter_outer,
            niter_inner=niter_inner,
            RegsL2=RegsL2,
            dataregsL2=dataregsL2,
            mu=mu,
            epsRL1s=epsRL1s,
            epsRL2s=epsRL2s,
            lambdaRL1s=lambdaRL1s,
            tol=tol,
            tau=tau,
            restart=restart,
            preallocate=preallocate,
            show=show,
        )
        kwargs_solver = {**kwargs, **(kwargs_solver or {})}
        x = self.run(
            x,
            engine=engine,
            show=show,
            itershow=itershow,
            show_inner=show_inner,
            **kwargs_solver,
        )
        self.finalize(show)
        return x, self.iiter, self.cost
