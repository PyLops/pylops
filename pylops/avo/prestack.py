__all__ = [
    "PrestackLinearModelling",
    "PrestackWaveletModelling",
    "PrestackInversion",
]

from collections.abc import Callable
from math import sqrt
from typing import Literal

import numpy as np
from scipy.sparse.linalg import lsqr

from pylops import (
    Diagonal,
    FirstDerivative,
    Identity,
    Laplacian,
    LinearOperator,
    MatrixMult,
    SecondDerivative,
    Transpose,
    VStack,
)
from pylops.avo.avo import AVOLinearModelling, akirichards, fatti, ps
from pylops.optimization.basic import cgls
from pylops.optimization.leastsquares import regularized_inversion
from pylops.optimization.sparsity import splitbregman
from pylops.signalprocessing import Convolve1D
from pylops.utils import dottest as Dottest
from pylops.utils.backend import (
    get_array_module,
    get_block_diag,
    get_lstsq,
    get_module_name,
    inplace_set,
)
from pylops.utils.signalprocessing import convmtx
from pylops.utils.typing import NDArray, ShapeLike, Tavolinearization

_linearizations = {"akirich": 3, "fatti": 3, "ps": 3}


def PrestackLinearModelling(
    wav: NDArray,
    theta: NDArray,
    vsvp: float | NDArray = 0.5,
    nt0: int = 1,
    spatdims: int | ShapeLike | None = None,
    linearization: Tavolinearization = "akirich",
    explicit: bool = False,
    kind: Literal["centered", "forward"] = "centered",
    name: str | None = None,
) -> LinearOperator:
    r"""Pre-stack linearized seismic modelling operator.

    Create operator to be applied to elastic property profiles
    for generation of band-limited seismic angle gathers from a
    linearized version of the Zoeppritz equation. The input model must
    be arranged in a vector of size :math:`n_m \times n_{t_0}\,(\times n_x \times n_y)`
    for ``explicit=True`` and :math:`n_{t_0} \times n_m \,(\times n_x \times n_y)`
    for ``explicit=False``. Similarly the output data is arranged in a
    vector of size :math:`n_{\theta} \times n_{t_0} \,(\times n_x \times n_y)`
    for ``explicit=True`` and :math:`n_{t_0} \times n_{\theta} \,(\times n_x \times n_y)`
    for ``explicit=False``.

    Parameters
    ----------
    wav : :obj:`numpy.ndarray`
        Wavelet in time domain (must had odd number of
        time samples and centered to zero). Note that the ``dtype`` of this
        variable will define that of the operator.

        Provide a 1d-array of size :math:`n_{wav}` for a single wavelet,
        or a 2d-array of size :math:`n_{\theta} \times n_{wav}` for one
        wavelet per incident angle (in the same order as ``theta``)
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees. Must have same ``dtype`` of ``wav`` (or
        it will be automatically casted to it)
    vsvp : :obj:`float` or :obj:`numpy.ndarray`
        :math:`V_S/V_P` ratio (constant or time/depth variant)
    nt0 : :obj:`int`, optional
        number of samples (if ``vsvp`` is a scalar)
    spatdims : :obj:`int` or :obj:`tuple`, optional
        Number of samples along spatial axis (or axes)
        (``None`` if only one dimension is available)
    linearization : `{"akirich", "fatti", "PS"}` or :obj:`callable`, optional
        * "akirich": Aki-Richards. See :py:func:`pylops.avo.avo.akirichards`.

        * "fatti": Fatti. See :py:func:`pylops.avo.avo.fatti`.

        * "PS": PS. See :py:func:`pylops.avo.avo.ps`.

        * Function with the same signature as :py:func:`pylops.avo.avo.akirichards`
    explicit : :obj:`bool`, optional
        Create a chained linear operator (``False``, preferred for large data)
        or a ``MatrixMult`` linear operator with dense matrix
        (``True``, preferred for small data)
    kind : :obj:`str`, optional
        Derivative kind (``centered`` or ``forward``).
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Returns
    -------
    Preop : :obj:`LinearOperator`
        pre-stack modelling operator.

    Raises
    ------
    NotImplementedError
        If ``linearization`` is not an implemented linearization
    NotImplementedError
        If ``kind`` is not ``forward`` nor ``centered``
    ValueError
        If ``wav`` is 2-dimensional and its first dimension differs from
        the number of angles

    Notes
    -----
    Pre-stack seismic modelling is the process of constructing seismic
    pre-stack data from three (or two) profiles of elastic parameters in time
    (or depth) domain. This can be easily achieved using the following
    forward model:

    .. math::
        d(t, \theta) = w(t, \theta) * \sum_{i=1}^{n_m} G_i(t, \theta) m_i(t)

    where :math:`w(t, \theta)` is the time domain seismic wavelet. In compact form:

    .. math::
        \mathbf{d}= \mathbf{G} \mathbf{m}

    On the other hand, pre-stack inversion aims at recovering the different
    profiles of elastic properties from the band-limited seismic
    pre-stack data.

    """
    ncp = get_array_module(wav)

    # define dtype to be used
    dtype = wav.dtype

    # cast theta to dtype of wav
    theta = theta.astype(dtype)

    # create vsvp profile
    vsvp = vsvp if isinstance(vsvp, ncp.ndarray) else vsvp * ncp.ones(nt0, dtype=dtype)
    nt0 = len(vsvp)
    ntheta = len(theta)

    # check kind is correctly selected
    if kind not in ["forward", "centered"]:
        raise NotImplementedError("%s not an available derivative kind..." % kind)

    # check wavelet shape
    if wav.ndim == 2 and wav.shape[0] != ntheta:
        msg = "first dimension of wav must be equal to the number of angles"
        raise ValueError(msg)

    # organize dimensions
    dims: ShapeLike | None
    if spatdims is None:
        dims = (nt0, ntheta)
        spatdims = None
    elif isinstance(spatdims, int):
        dims = (nt0, ntheta, spatdims)
        spatdims = (spatdims,)
    else:
        dims = (nt0, ntheta) + spatdims

    if explicit:
        # Create AVO operator
        if linearization == "akirich":
            G = akirichards(theta, vsvp, n=nt0)
        elif linearization == "fatti":
            G = fatti(theta, vsvp, n=nt0)
        elif linearization == "ps":
            G = ps(theta, vsvp, n=nt0)
        elif callable(linearization):
            G = linearization(theta, vsvp, n=nt0)
        else:
            raise NotImplementedError(
                "%s not an available linearization..." % linearization
            )
        nG = len(G)
        G = [
            ncp.hstack([ncp.diag(G_[itheta] * ncp.ones(nt0, dtype=dtype)) for G_ in G])
            for itheta in range(ntheta)
        ]
        G = ncp.vstack(G).reshape(ntheta * nt0, nG * nt0)

        # Create derivative operator
        if kind == "centered":
            D = ncp.diag(0.5 * ncp.ones(nt0 - 1, dtype=dtype), k=1) - ncp.diag(
                0.5 * ncp.ones(nt0 - 1, dtype=dtype), k=-1
            )
            D = inplace_set(ncp.array(0.0), D, 0)
            D = inplace_set(ncp.array(0.0), D, -1)
        else:
            D = ncp.diag(ncp.ones(nt0 - 1, dtype=dtype), k=1) - ncp.diag(
                ncp.ones(nt0, dtype=dtype), k=0
            )
            D = inplace_set(ncp.array(0.0), D, -1)
        D = get_block_diag(theta)(*([D] * nG))

        # Create wavelet operator
        if wav.ndim == 1:
            C = [ncp.asarray(convmtx(wav, nt0, len(wav) // 2)[:nt0])] * ntheta
        else:
            C = [ncp.asarray(convmtx(w, nt0, wav.shape[1] // 2)[:nt0]) for w in wav]
        C = get_block_diag(theta)(*C)

        # Combine operators
        M = ncp.dot(C, ncp.dot(G, D))
        Preop = MatrixMult(M, otherdims=spatdims, dtype=dtype)

    else:
        # Create wavelet operator
        nwav = wav.shape[-1]
        if wav.ndim == 1:
            h = wav
        else:
            # one filter per angle, broadcast over the spatial axes
            h = wav.T.reshape((nwav, ntheta) + (1,) * (len(dims) - 2))
        Cop = Convolve1D(dims, h=h, offset=nwav // 2, axis=0, dtype=dtype)

        # create AVO operator
        AVOop = AVOLinearModelling(
            theta, vsvp, spatdims=spatdims, linearization=linearization, dtype=dtype
        )

        # Create derivative operator
        dimsm = list(dims)
        dimsm[1] = AVOop.npars
        Dop = FirstDerivative(dimsm, axis=0, sampling=1.0, kind=kind, dtype=dtype)
        Preop = Cop * AVOop * Dop

    Preop.name = name
    return Preop


def PrestackWaveletModelling(
    m: NDArray,
    theta: NDArray,
    nwav: int,
    wavc: int | None = None,
    vsvp: float | NDArray = 0.5,
    linearization: Tavolinearization | Callable = "akirich",
    name: str | None = None,
) -> LinearOperator:
    r"""Pre-stack linearized seismic modelling operator for wavelet.

    Create operator to be applied to a wavelet for generation of
    band-limited seismic angle gathers using a linearized version
    of the Zoeppritz equation.

    Parameters
    ----------
    m : :obj:`numpy.ndarray`
        elastic parameter profiles of size :math:`[n_{t_0} \times N]`
        where :math:`N=3,\,2`. Note that the ``dtype`` of this
        variable will define that of the operator
    theta : :obj:`int`
        Incident angles in degrees. Must have same ``dtype`` of ``m`` (or
        it will be automatically cast to it)
    nwav : :obj:`numpy.ndarray`
        Number of samples of wavelet to be applied/estimated
    wavc : :obj:`int`, optional
        Index of the center of the wavelet
    vsvp : :obj:`numpy.ndarray` or :obj:`float`, optional
        :math:`V_S/V_P` ratio
    linearization : `{"akirich", "fatti", "PS"}` or :obj:`callable`, optional
        * "akirich": Aki-Richards. See :py:func:`pylops.avo.avo.akirichards`.

        * "fatti": Fatti. See :py:func:`pylops.avo.avo.fatti`.

        * "PS": PS. See :py:func:`pylops.avo.avo.ps`.

        * Function with the same signature as :py:func:`pylops.avo.avo.akirichards`
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Returns
    -------
    Mconv : :obj:`LinearOperator`
        pre-stack modelling operator for wavelet estimation.

    Raises
    ------
    NotImplementedError
        If ``linearization`` is not an implemented linearization

    Notes
    -----
    Pre-stack seismic modelling for wavelet estimate is the process
    of constructing seismic reflectivities using three (or two)
    profiles of elastic parameters in time (or depth)
    domain arranged in an input vector :math:`\mathbf{m}`
    of size :math:`n_{t_0} \times N`:

    .. math::
        d(t, \theta) =  \sum_{i=1}^N G_i(t, \theta) m_i(t) * w(t)

    where :math:`w(t)` is the time domain seismic wavelet. In compact form:

    .. math::
        \mathbf{d}= \mathbf{G} \mathbf{w}

    On the other hand, pre-stack wavelet estimation aims at
    recovering the wavelet given knowledge of the band-limited
    seismic pre-stack data and the elastic parameter profiles.

    """
    ncp = get_array_module(theta)

    # define dtype to be used
    dtype = m.dtype  # ensure m.dtype rules that of operator
    theta = theta.astype(dtype)

    # Create vsvp profile
    vsvp = (
        vsvp
        if isinstance(vsvp, ncp.ndarray)
        else vsvp * ncp.ones(m.shape[0], dtype=dtype)
    )
    wavc = nwav // 2 if wavc is None else wavc
    nt0 = len(vsvp)
    ntheta = len(theta)

    # Create AVO operator
    if linearization == "akirich":
        G = akirichards(theta, vsvp, n=nt0)
    elif linearization == "fatti":
        G = fatti(theta, vsvp, n=nt0)
    elif linearization == "ps":
        G = ps(theta, vsvp, n=nt0)
    elif callable(linearization):
        G = linearization(theta, vsvp, n=nt0)
    else:
        msg = f"{linearization} is not an available linearization..."
        raise NotImplementedError(msg)
    nG = len(G)
    G = [
        ncp.hstack([ncp.diag(G_[itheta] * ncp.ones(nt0, dtype=dtype)) for G_ in G])
        for itheta in range(ntheta)
    ]
    G = ncp.vstack(G).reshape(ntheta * nt0, nG * nt0)

    # Create derivative operator
    D = ncp.diag(0.5 * np.ones(nt0 - 1, dtype=dtype), k=1) - ncp.diag(
        0.5 * np.ones(nt0 - 1, dtype=dtype), k=-1
    )
    D = inplace_set(ncp.array(0.0), D, 0)
    D = inplace_set(ncp.array(0.0), D, -1)
    D = get_block_diag(theta)(*([D] * nG))

    # Create infinite-reflectivity data
    M = ncp.dot(G, ncp.dot(D, m.T.ravel())).reshape(ntheta, nt0)
    Mconv = VStack(
        [
            MatrixMult(convmtx(M[itheta], nwav, wavc)[:nt0], dtype=dtype)
            for itheta in range(ntheta)
        ]
    )
    Mconv.name = name
    return Mconv


def PrestackInversion(
    data: NDArray,
    theta: NDArray,
    wav: NDArray,
    m0: NDArray | None = None,
    linearization: Tavolinearization | list[Tavolinearization] = "akirich",
    explicit: bool = False,
    simultaneous: bool = False,
    epsI: float | None = None,
    epsR: float | list[float] | tuple[float, ...] | None = None,
    dottest: bool = False,
    returnres: bool = False,
    epsRL1: float | None = None,
    kind: Literal["centered", "forward"] = "centered",
    vsvp: float | NDArray = 0.5,
    **kwargs_solver,
) -> NDArray | tuple[NDArray, NDArray]:
    r"""Pre-stack linearized seismic inversion.

    Invert pre-stack seismic operator to retrieve a set of elastic property
    profiles from band-limited seismic pre-stack data (i.e., angle gathers).
    Depending on the choice of input parameters, inversion can be
    trace-by-trace with explicit operator or global with either
    explicit or linear operator.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        Band-limited seismic post-stack data of size
        :math:`[(n_\text{lins} \times) \, n_{t_0} \times n_{\theta} \, (\times n_x \times n_y)]`
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees
    wav : :obj:`numpy.ndarray`
        Wavelet in time domain (must had odd number of elements
        and centered to zero). Provide a 1d array for a single wavelet, or a
        2d array of size :math:`n_{\theta} \times n_{wav}` for one wavelet per
        incident angle
    m0 : :obj:`numpy.ndarray`, optional
        Background model of size :math:`[n_{t_0} \times n_{m}
        \,(\times n_x \times n_y)]`
    linearization : `{"akirich", "fatti", "PS"}` or :obj:`list`, optional
        * "akirich": Aki-Richards. See :py:func:`pylops.avo.avo.akirichards`.

        * "fatti": Fatti. See :py:func:`pylops.avo.avo.fatti`.

        * "PS": PS. See :py:func:`pylops.avo.avo.ps`.

        * List which is a combination of previous options (required only when ``m0 is None``).

    explicit : :obj:`bool`, optional
        Create a chained linear operator (``False``, preferred for large data)
        or a ``MatrixMult`` linear operator with dense matrix
        (``True``, preferred for small data)
    simultaneous : :obj:`bool`, optional
        Simultaneously invert entire data (``True``) or invert
        trace-by-trace (``False``) when using ``explicit`` operator
        (note that the entire data is always inverted when working
        with linear operator)
    epsI : :obj:`float` or :obj:`list`, optional
        Damping factor(s) for Tikhonov regularization term. If a list of
        :math:`n_{m}` elements is provided, the regularization term will have
        different strength for each elastic property
    epsR : :obj:`float`, :obj:`list` or :obj:`tuple`, optional
        Smoothing weight for the time or spatial derivatives. Supply a scalar
        for uniform smoothing or one weight per elastic property in model
        order. With ``epsRL1``, these weights apply only to spatial smoothing
        and have no effect on a single trace.
    dottest : :obj:`bool`, optional
        Apply dot-test
    returnres : :obj:`bool`, optional
        Return residuals
    epsRL1 : :obj:`float`, optional
        Damping factor for additional blockiness regularization term
    kind : :obj:`str`, optional
        Derivative kind (``centered`` or ``forward``).
    vsvp : :obj:`float` or :obj:`numpy.ndarray`
        :math:`V_S/V_P` ratio (constant or time/depth variant)
    **kwargs_solver
        Arbitrary keyword arguments for :py:func:`scipy.linalg.lstsq`
        solver (if ``explicit=True`` and  ``epsR=None``)
        or :py:func:`scipy.sparse.linalg.lsqr` solver (if ``explicit=False``
        and/or ``epsR`` is not ``None``))

    Returns
    -------
    minv : :obj:`numpy.ndarray`
        Inverted model of size :math:`[n_{t_0} \times n_{m}
        \,(\times n_x \times n_y)]`
    datar : :obj:`numpy.ndarray`
        Residual data (i.e., data - background data) of
        size :math:`[n_{t_0} \times n_{\theta} \,(\times n_x \times n_y)]`

    Raises
    ------
    NotImplementedError
        If both ``m0`` and ``linearization`` are ``None``
    ValueError
        If the number of elastic properties in ``m0`` differs from that of
        the chosen ``linearization``
    ValueError
        If ``data`` and ``m0`` do not have the same time and space axes
    ValueError
        If the number of weights in ``epsI`` or ``epsR`` differs from the number
        of elastic properties

    Notes
    -----
    The different choices of cost functions and solvers used in the
    seismic pre-stack inversion module follow the same convention of the
    seismic post-stack inversion module.

    Refer to :py:func:`pylops.avo.poststack.PoststackInversion` for
    more details.
    """
    ncp = get_array_module(data)

    # find out dimensions
    if m0 is None and linearization is None:
        msg = "Either m0 or linearization must be provided"
        raise NotImplementedError(msg)
    nm = _linearizations[
        linearization if isinstance(linearization, str) else linearization[0]
    ]
    if m0 is not None and m0.shape[1] != nm:
        msg = (
            f"m0 must have {nm} elastic properties along its second "
            f"axis for the chosen linearization, got {m0.shape[1]}"
        )
        raise ValueError(msg)

    data_shape = data.shape
    data_ndim = data.ndim
    n_lins = 1
    multi = 0
    if not isinstance(linearization, str):
        n_lins = data_shape[0]
        data_shape = data_shape[1:]
        data_ndim -= 1
        multi = 1

    if data_ndim == 2:
        dims = 1
        nt0, ntheta = data_shape
        nspat = None
        nspatprod = nx = 1
    elif data_ndim == 3:
        dims = 2
        nt0, ntheta, nx = data_shape
        nspat = (nx,)
        nspatprod = nx
    else:
        dims = 3
        nt0, ntheta, nx, ny = data_shape
        nspat = (nx, ny)
        nspatprod = nx * ny
        data = data.reshape(nt0, ntheta, nspatprod)

    # check if background model and data have same shape
    if m0 is not None:
        if (
            nt0 != m0.shape[0]
            or (dims >= 2 and nx != m0.shape[2])
            or (dims == 3 and ny != m0.shape[3])
        ):
            msg = "data and m0 must have the same time and space axes"
            raise ValueError(msg)

    # create operator
    if isinstance(linearization, str):
        # single operator
        PPop = PrestackLinearModelling(
            wav,
            theta,
            vsvp=vsvp,
            nt0=nt0,
            spatdims=nspat,
            linearization=linearization,
            explicit=explicit,
            kind=kind,
        )
    else:
        # multiple operators
        if not isinstance(wav, (list, tuple)):
            wav = [
                wav,
            ] * n_lins
        PPop = [
            PrestackLinearModelling(
                w,
                theta,
                vsvp=vsvp,
                nt0=nt0,
                spatdims=nspat,
                linearization=lin,
                explicit=explicit,
            )
            for w, lin in zip(wav, linearization, strict=True)
        ]
        if explicit:
            PPop = MatrixMult(
                np.vstack([Op.A for Op in PPop]), otherdims=nspat, dtype=PPop[0].A.dtype
            )
        else:
            PPop = VStack(PPop)

    if dottest:
        Dottest(
            PPop,
            n_lins * nt0 * ntheta * nspatprod,
            nt0 * nm * nspatprod,
            raiseerror=True,
            verb=True,
            backend=get_module_name(ncp),
        )

    # swap axes for explicit operator
    if explicit:
        data = data.swapaxes(0 + multi, 1 + multi)
        if m0 is not None:
            m0 = m0.swapaxes(0, 1)

    # invert model
    if epsR is None:
        # create and remove background data from original data
        datar = data.ravel() if m0 is None else data.ravel() - PPop * m0.ravel()
        # inversion without spatial regularization
        if explicit:
            if epsI is None and not simultaneous:
                # solve unregularized equations independently trace-by-trace
                minv = get_lstsq(data)(
                    PPop.A,
                    datar.reshape(n_lins * nt0 * ntheta, nspatprod).squeeze(),
                    **kwargs_solver,
                )[0]
            elif epsI is None and simultaneous:
                # solve unregularized equations simultaneously
                if ncp == np:
                    minv = lsqr(PPop, datar, **kwargs_solver)[0]
                else:
                    minv = cgls(
                        PPop,
                        datar,
                        x0=ncp.zeros(int(PPop.shape[1]), PPop.dtype),
                        **kwargs_solver,
                    )[0]
            elif epsI is not None:
                # create regularized normal equations
                PP = ncp.dot(PPop.A.T, PPop.A) + epsI * ncp.eye(
                    nt0 * nm, dtype=PPop.A.dtype
                )
                datarn = np.dot(PPop.A.T, datar.reshape(nt0 * ntheta, nspatprod))
                if not simultaneous:
                    # solve regularized normal eqs. trace-by-trace
                    minv = get_lstsq(data)(PP, datarn, **kwargs_solver)[0]
                else:
                    # solve regularized normal equations simultaneously
                    PPop_reg = MatrixMult(PP, otherdims=nspatprod)
                    if ncp == np:
                        minv = lsqr(PPop_reg, datarn.ravel(), **kwargs_solver)[0]
                    else:
                        minv = cgls(
                            PPop_reg,
                            datarn.ravel(),
                            x0=ncp.zeros(int(PPop_reg.shape[1]), PPop_reg.dtype),
                            **kwargs_solver,
                        )[0]
        else:
            # solve unregularized normal equations simultaneously with lop
            if ncp == np:
                minv = lsqr(PPop, datar, **kwargs_solver)[0]
            else:
                minv = cgls(
                    PPop,
                    datar,
                    x0=ncp.zeros(int(PPop.shape[1]), PPop.dtype),
                    **kwargs_solver,
                )[0]
    else:
        # Regularizers use time-major models, whilst explicit modelling uses
        # property-major. All problems are setup using the latter convention,
        # and transposition operators are used to accommodate for the former
        if explicit:
            Top = Transpose((nm, nt0, nspatprod), axes=(1, 0, 2), dtype=PPop.dtype)
        # Create Tikhonov regularization
        if epsI is not None:
            if isinstance(epsI, (list, tuple)):
                if len(epsI) != nm:
                    msg = f"epsI must be a scalar or a list of size nm, got {epsI}"
                    raise ValueError(msg)
                RegI = Diagonal(np.array(epsI), dims=(nt0, nm, nspatprod), axis=1)
                if explicit:
                    RegI = RegI @ Top
            else:
                # scalar damping is invariant to the model ordering
                RegI = epsI * Identity(nt0 * nm * nspatprod)

        # Weight the smoothing residuals in time-major order.
        if isinstance(epsR, (list, tuple)):
            if len(epsR) != nm:
                msg = f"epsR must have one weight per elastic property, got {epsR}"
                raise ValueError(msg)
            # Split Bregman weights the squared norm, not the residual.
            weights = epsR if epsRL1 is None else [sqrt(eps) for eps in epsR]
            weight_op = Diagonal(
                ncp.asarray(weights, dtype=PPop.dtype),
                dims=(nt0, nm, nspatprod),
                axis=1,
                dtype=PPop.dtype,
            )
            epsR = 1.0
        else:
            weight_op = None

        if epsRL1 is None:
            # L2 inversion with spatial regularization
            if dims == 1:
                Regop = SecondDerivative((nt0, nm), axis=0, dtype=PPop.dtype)
            elif dims == 2:
                Regop = Laplacian((nt0, nm, nx), axes=(0, 2), dtype=PPop.dtype)
            else:
                Regop = Laplacian((nt0, nm, nx, ny), axes=(2, 3), dtype=PPop.dtype)
            if weight_op is not None:
                Regop = weight_op @ Regop
            if explicit:
                Regop = Regop @ Top
            if epsI is None:
                Regop = (Regop,)
                epsR = (epsR,)
            else:
                Regop = (Regop, RegI)
                epsR = (epsR, 1)
            minv = regularized_inversion(
                PPop,
                data.ravel(),
                Regop,
                x0=m0.ravel() if m0 is not None else None,
                epsRs=epsR,
                **kwargs_solver,
            )[0]
        else:
            # Blockiness-promoting inversion with spatial regularization
            if dims == 1:
                RegL1op = FirstDerivative(nt0 * nm, dtype=PPop.dtype)
                RegL2op = None
            elif dims == 2:
                RegL1op = FirstDerivative((nt0, nm, nx), axis=0, dtype=PPop.dtype)
                RegL2op = SecondDerivative((nt0, nm, nx), axis=2, dtype=PPop.dtype)
            else:
                RegL1op = FirstDerivative((nt0, nm, nx, ny), axis=0, dtype=PPop.dtype)
                RegL2op = Laplacian((nt0, nm, nx, ny), axes=(2, 3), dtype=PPop.dtype)
            if weight_op is not None and RegL2op is not None:
                RegL2op = weight_op @ RegL2op
            if explicit:
                RegL1op = RegL1op @ Top
                if RegL2op is not None:
                    RegL2op = RegL2op @ Top
            # A single trace has no lateral derivative to penalize.
            regs_l2: list[LinearOperator] = []
            epsRL2s: list[float] = []
            if RegL2op is not None:
                regs_l2.append(RegL2op)
                epsRL2s.append(epsR)
            if epsI is not None:
                regs_l2.append(RegI)
                epsRL2s.append(1.0)
            epsRL1 = (epsRL1,)
            if "mu" in kwargs_solver.keys():
                mu = kwargs_solver["mu"]
                kwargs_solver.pop("mu")
            else:
                mu = 1.0
            if "niter_outer" in kwargs_solver.keys():
                niter_outer = kwargs_solver["niter_outer"]
                kwargs_solver.pop("niter_outer")
            else:
                niter_outer = 3
            if "niter_inner" in kwargs_solver.keys():
                niter_inner = kwargs_solver["niter_inner"]
                kwargs_solver.pop("niter_inner")
            else:
                niter_inner = 5
            minv = splitbregman(
                PPop,
                data.ravel(),
                [RegL1op],
                RegsL2=regs_l2 or None,
                epsRL1s=epsRL1,
                epsRL2s=epsRL2s or None,
                mu=mu,
                niter_outer=niter_outer,
                niter_inner=niter_inner,
                x0=None if m0 is None else m0.ravel(),
                **kwargs_solver,
            )[0]

    # compute residual
    if returnres:
        if epsR is None:
            # not in-place to avoid overwriting data
            datar = datar - PPop * minv.ravel()
        else:
            datar = data.ravel() - PPop * minv.ravel()

    # re-swap axes for explicit operator
    if explicit:
        if m0 is not None:
            m0 = m0.swapaxes(0, 1)

    # reshape inverted model and residual data
    if dims == 1:
        if explicit:
            minv = minv.reshape(nm, nt0).swapaxes(0, 1)
            if returnres:
                datar = (
                    datar.reshape(n_lins, ntheta, nt0)
                    .squeeze()
                    .swapaxes(0 + multi, 1 + multi)
                )
        else:
            minv = minv.reshape(nt0, nm)
            if returnres:
                datar = datar.reshape(n_lins, nt0, ntheta).squeeze()
    elif dims == 2:
        if explicit:
            minv = minv.reshape(nm, nt0, nx).swapaxes(0, 1)
            if returnres:
                datar = (
                    datar.reshape(n_lins, ntheta, nt0, nx)
                    .squeeze()
                    .swapaxes(0 + multi, 1 + multi)
                )
        else:
            minv = minv.reshape(nt0, nm, nx)
            if returnres:
                datar = datar.reshape(n_lins, nt0, ntheta, nx).squeeze()
    else:
        if explicit:
            minv = minv.reshape(nm, nt0, nx, ny).swapaxes(0, 1)
            if returnres:
                datar = (
                    datar.reshape(n_lins, ntheta, nt0, nx, ny)
                    .squeeze()
                    .swapaxes(0 + multi, 1 + multi)
                )
        else:
            minv = minv.reshape(nt0, nm, nx, ny)
            if returnres:
                datar = datar.reshape(n_lins, nt0, ntheta, nx, ny).squeeze()

    if m0 is not None and epsR is None:
        minv = minv + m0

    if returnres:
        return minv, datar
    else:
        return minv
