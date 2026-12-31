__all__ = [
    "zoeppritz_scattering",
    "zoeppritz_element",
    "zoeppritz_pp",
    "approx_zoeppritz_pp",
    "akirichards",
    "fatti",
    "ps",
    "AVOLinearModelling",
]


import numpy as np

from pylops import LinearOperator
from pylops.utils._internal import _value_or_sized_to_tuple
from pylops.utils.backend import array_concat, get_array_module, xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import DTypeLike, NDArray, Tavolinearization


def zoeppritz_scattering(
    vp1: float,
    vs1: float,
    rho1: float,
    vp0: float,
    vs0: float,
    rho0: float,
    theta1: float | NDArray,
) -> NDArray:
    r"""Zoeppritz solution.

    Calculates the angle dependent p-wave reflectivity of an
    interface between two media for a set of incident angles.

    Parameters
    ----------
    vp1 : :obj:`float`
        P-wave velocity of the upper medium
    vs1 : :obj:`float`
        S-wave velocity of the upper medium
    rho1 : :obj:`float`
        Density of the upper medium
    vp0 : :obj:`float`
        P-wave velocity of the lower medium
    vs0 : :obj:`float`
        S-wave velocity of the lower medium
    rho0 : :obj:`float`
        Density of the lower medium
    theta1 : :obj:`numpy.ndarray` or :obj:`float`
        Incident angles in degrees

    Returns
    -------
    zoep : :obj:`numpy.ndarray`
        :math:`4 \times 4` matrix representing the scattering matrix for the
        incident angle ``theta1``

    See also
    --------
    zoeppritz_element : Single reflectivity element of Zoeppritz solution
    zoeppritz_pp : PP reflectivity element of Zoeppritz solution

    """
    ncp = get_array_module(theta1)

    # Create theta1 array of angles in radiants
    if isinstance(theta1, (int, float)):
        theta1 = ncp.array(
            [
                float(theta1),
            ]
        )
    elif isinstance(theta1, (list, tuple)):
        theta1 = ncp.array(theta1)
    theta1 = ncp.radians(theta1)

    # Set the ray parameter p
    p = ncp.sin(theta1) / vp1

    # Calculate reflection & transmission angles for Zoeppritz
    theta2 = ncp.arcsin(p * vp0)  # Trans. angle of P-wave
    phi1 = ncp.arcsin(p * vs1)  # Refl. angle of converted S-wave
    phi2 = ncp.arcsin(p * vs0)  # Trans. angle of converted S-wave

    # Matrix form of Zoeppritz equation
    M = ncp.array(
        [
            [-ncp.sin(theta1), -ncp.cos(phi1), ncp.sin(theta2), ncp.cos(phi2)],
            [ncp.cos(theta1), -ncp.sin(phi1), ncp.cos(theta2), -ncp.sin(phi2)],
            [
                2 * rho1 * vs1 * ncp.sin(phi1) * ncp.cos(theta1),
                rho1 * vs1 * (1 - 2 * ncp.sin(phi1) ** 2),
                2 * rho0 * vs0 * ncp.sin(phi2) * ncp.cos(theta2),
                rho0 * vs0 * (1 - 2 * ncp.sin(phi2) ** 2),
            ],
            [
                -rho1 * vp1 * (1 - 2 * ncp.sin(phi1) ** 2),
                rho1 * vs1 * ncp.sin(2 * phi1),
                rho0 * vp0 * (1 - 2 * ncp.sin(phi2) ** 2),
                -rho0 * vs0 * ncp.sin(2 * phi2),
            ],
        ],
        dtype="float",
    )

    N = ncp.array(
        [
            [ncp.sin(theta1), ncp.cos(phi1), -ncp.sin(theta2), -ncp.cos(phi2)],
            [ncp.cos(theta1), -ncp.sin(phi1), ncp.cos(theta2), -ncp.sin(phi2)],
            [
                2 * rho1 * vs1 * ncp.sin(phi1) * ncp.cos(theta1),
                rho1 * vs1 * (1 - 2 * ncp.sin(phi1) ** 2),
                2 * rho0 * vs0 * ncp.sin(phi2) * ncp.cos(theta2),
                rho0 * vs0 * (1 - 2 * ncp.sin(phi2) ** 2),
            ],
            [
                rho1 * vp1 * (1 - 2 * ncp.sin(phi1) ** 2),
                -rho1 * vs1 * ncp.sin(2 * phi1),
                -rho0 * vp0 * (1 - 2 * ncp.sin(phi2) ** 2),
                rho0 * vs0 * ncp.sin(2 * phi2),
            ],
        ],
        dtype="float",
    )

    # Create Zoeppritz coefficient for all angles
    zoep = ncp.zeros((4, 4, M.shape[-1]))
    for i in range(M.shape[-1]):
        Mi = M[..., i]
        Ni = N[..., i]
        dt = ncp.dot(ncp.linalg.inv(Mi), Ni)
        zoep[..., i] = dt

    return zoep


def zoeppritz_element(
    vp1: float,
    vs1: float,
    rho1: float,
    vp0: float,
    vs0: float,
    rho0: float,
    theta1: float | NDArray,
    element: str = "PdPu",
) -> NDArray:
    """Single element of Zoeppritz solution.

    Simple wrapper to :py:class:`pylops.avo.avo.scattering_matrix`,
    returning any mode reflection coefficient from the Zoeppritz
    scattering matrix for specific combination of incident
    and reflected wave and a set of incident angles

    Parameters
    ----------
    vp1 : :obj:`float`
        P-wave velocity of the upper medium
    vs1 : :obj:`float`
        S-wave velocity of the upper medium
    rho1 : :obj:`float`
        Density of the upper medium
    vp0 : :obj:`float`
        P-wave velocity of the lower medium
    vs0 : :obj:`float`
        S-wave velocity of the lower medium
    rho0 : :obj:`float`
        Density of the lower medium
    theta1 : :obj:`numpy.ndarray` or :obj:`float`
        Incident angles in degrees
    element : :obj:`str`, optional
        Specific choice of incident and reflected wave combining
        any two of the following strings: ``Pd`` P-wave downgoing,
        ``Sd`` S-wave downgoing, ``Pu`` P-wave upgoing,
        ``Su`` S-wave upgoing (e.g., ``PdPu``)

    Returns
    -------
    refl : :obj:`numpy.ndarray`
        reflectivity values for all input angles for specific combination
        of incident and reflected wave.

    See also
    --------
    zoeppritz_scattering : Zoeppritz solution
    zoeppritz_pp : PP reflectivity element of Zoeppritz solution

    """
    elements = np.array(
        [
            ["PdPu", "SdPu", "PuPu", "SuPu"],
            ["PdSu", "SdSu", "PuSu", "SuSu"],
            ["PdPd", "SdPd", "PuPd", "SuPd"],
            ["PdSd", "SdSd", "PuSd", "SuSd"],
        ]
    )
    refl = zoeppritz_scattering(vp1, vs1, rho1, vp0, vs0, rho0, theta1)
    idx = np.where(elements == element)
    return np.squeeze(refl[idx])


def zoeppritz_pp(
    vp1: float,
    vs1: float,
    rho1: float,
    vp0: float,
    vs0: float,
    rho0: float,
    theta1: float | NDArray,
) -> NDArray:
    """PP reflection coefficient from the Zoeppritz scattering matrix.

    Simple wrapper to :py:class:`pylops.avo.avo.scattering_matrix`,
    returning the PP reflection coefficient from the Zoeppritz
    scattering matrix for a set of incident angles

    Parameters
    ----------
    vp1 : :obj:`float`
        P-wave velocity of the upper medium
    vs1 : :obj:`float`
        S-wave velocity of the upper medium
    rho1 : :obj:`float`
        Density of the upper medium
    vp0 : :obj:`float`
        P-wave velocity of the lower medium
    vs0 : :obj:`float`
        S-wave velocity of the lower medium
    rho0 : :obj:`float`
        Density of the lower medium
    theta1 : :obj:`numpy.ndarray` or :obj:`float`
        Incident angles in degrees

    Returns
    -------
    PPrefl : :obj:`numpy.ndarray`
        PP reflectivity values for all input angles.

    See also
    --------
    zoeppritz_scattering : Zoeppritz solution
    zoeppritz_element : Single reflectivity element of Zoeppritz solution

    """
    PPrefl = zoeppritz_element(vp1, vs1, rho1, vp0, vs0, rho0, theta1, "PdPu")
    return PPrefl


def approx_zoeppritz_pp(
    vp1: list | tuple | NDArray,
    vs1: list | tuple | NDArray,
    rho1: list | tuple | NDArray,
    vp0: list | tuple | NDArray,
    vs0: list | tuple | NDArray,
    rho0: list | tuple | NDArray,
    theta1: float | NDArray,
) -> NDArray:
    """PP reflection coefficient from the approximate Zoeppritz equation.

    Approximate calculation of PP reflection from the Zoeppritz
    scattering matrix for a set of incident angles [1]_.

    .. [1] Dvorkin et al. Seismic Reflections of Rock Properties.
       Cambridge. 2014.

    Parameters
    ----------
    vp1 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        P-wave velocity of the upper medium
    vs1 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        S-wave velocity of the upper medium
    rho1 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        Density of the upper medium
    vp0 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        P-wave velocity of the lower medium
    vs0 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        S-wave velocity of the lower medium
    rho0 : :obj:`numpy.ndarray` or :obj:`list` or :obj:`tuple`
        Density of the lower medium
    theta1 : :obj:`numpy.ndarray` or :obj:`float`
        Incident angles in degrees

    Returns
    -------
    PPrefl : :obj:`numpy.ndarray`
        PP reflectivity values for all input angles.

    See also
    --------
    zoeppritz_scattering : Zoeppritz solution
    zoeppritz_element : Single reflectivity element of Zoeppritz solution
    zoeppritz_pp : PP reflectivity element of Zoeppritz solution

    """
    ncp = get_array_module(theta1)

    vp1_a, vs1_a, rho1_a = ncp.array(vp1), ncp.array(vs1), ncp.array(rho1)
    vp0_a, vs0_a, rho0_a = ncp.array(vp0), ncp.array(vs0), ncp.array(rho0)

    # Incident P
    theta1_a = (
        theta1[:, ncp.newaxis]
        if vp1_a.size > 1 and not isinstance(theta1, (int, float, np.number))
        else theta1
    )
    theta1_a = ncp.deg2rad(theta1_a)

    # Ray parameter and reflected P
    p = ncp.sin(theta1_a) / vp1_a
    theta0 = ncp.arcsin(p * vp0_a)

    # Reflected S
    phi1 = ncp.arcsin(p * vs1_a)
    # Transmitted S
    phi0 = ncp.arcsin(p * vs0_a)

    # Coefficients
    a = rho0_a * (1 - 2 * ncp.sin(phi0) ** 2.0) - rho1_a * (
        1 - 2 * ncp.sin(phi1) ** 2.0
    )
    b = rho0_a * (1 - 2 * ncp.sin(phi0) ** 2.0) + 2 * rho1_a * ncp.sin(phi1) ** 2.0
    c = rho1_a * (1 - 2 * ncp.sin(phi1) ** 2.0) + 2 * rho0_a * ncp.sin(phi0) ** 2.0
    d = 2 * (rho0_a * vs0_a**2 - rho1_a * vs1_a**2)

    E = (b * ncp.cos(theta1_a) / vp1_a) + (c * ncp.cos(theta0) / vp0_a)
    F = (b * ncp.cos(phi1) / vs1_a) + (c * ncp.cos(phi0) / vs0_a)
    G = a - d * ncp.cos(theta1_a) / vp1_a * ncp.cos(phi0) / vs0_a
    H = a - d * ncp.cos(theta0) / vp0_a * ncp.cos(phi1) / vs1_a

    D = E * F + G * H * p**2

    rpp = (1 / D) * (
        F * (b * (ncp.cos(theta1_a) / vp1_a) - c * (ncp.cos(theta0) / vp0_a))
        - H * p**2 * (a + d * (ncp.cos(theta1_a) / vp1_a) * (ncp.cos(phi0) / vs0_a))
    )

    return rpp


def akirichards(
    theta: NDArray,
    vsvp: float | NDArray,
    n: int = 1,
) -> tuple[NDArray, NDArray, NDArray]:
    r"""Three terms Aki-Richards approximation.

    Computes the coefficients of the of three terms Aki-Richards approximation
    for a set of angles and a constant or variable VS/VP ratio.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees
    vsvp : :obj:`numpy.ndarray` or :obj:`float`
        :math:`V_S/V_P` ratio
    n : :obj:`int`, optional
        Number of samples (if ``vsvp`` is a scalar)

    Returns
    -------
    G1 : :obj:`numpy.ndarray`
        First coefficient of three terms Aki-Richards approximation
        :math:`[n_\theta  \times  n_\text{vsvp}]`
    G2 : :obj:`numpy.ndarray`
        Second coefficient of three terms Aki-Richards approximation
        :math:`[n_\theta  \times  n_\text{vsvp}]`
    G3 : :obj:`numpy.ndarray`
        Third coefficient of three terms Aki-Richards approximation
        :math:`[n_\theta  \times  n_\text{vsvp}]`

    Notes
    -----
    The three terms Aki-Richards approximation [1]_, [2]_, is used to compute the
    reflection coefficient as linear combination of contrasts in
    :math:`V_P`, :math:`V_S`, and :math:`\rho.` More specifically:

    .. math::
        R(\theta) = G_1(\theta) \frac{\Delta V_P}{\overline{V}_P} + G_2(\theta)
        \frac{\Delta V_S}{\overline{V}_S} + G_3(\theta)
        \frac{\Delta \rho}{\overline{\rho}}

    where

    .. math::
        \begin{aligned}
        G_1(\theta) &= \frac{1}{2 \cos^2 \theta},\\
        G_2(\theta) &= -4 (V_S/V_P)^2 \sin^2 \theta,\\
         G_3(\theta) &= 0.5 - 2 (V_S/V_P)^2 \sin^2 \theta,\\
         \frac{\Delta V_P}{\overline{V}_P} &= 2 \frac{V_{P,2}-V_{P,1}}{V_{P,2}+V_{P,1}},\\
         \frac{\Delta V_S}{\overline{V}_S} &= 2 \frac{V_{S,2}-V_{S,1}}{V_{S,2}+V_{S,1}}, \\
         \frac{\Delta \rho}{\overline{\rho}} &= 2 \frac{\rho_2-\rho_1}{\rho_2+\rho_1}.
        \end{aligned}

    .. [1] https://wiki.seg.org/wiki/AVO_equations

    .. [2] Aki, K., and Richards, P. G. (2002). Quantitative Seismology (2nd ed.). University Science Books.

    """
    ncp = get_array_module(theta)

    theta = ncp.deg2rad(theta)
    vsvp_a = vsvp * ncp.ones(n) if isinstance(vsvp, (int, float, np.number)) else vsvp

    theta = theta[:, ncp.newaxis] if vsvp_a.size > 1 else theta
    vsvp_a = vsvp_a[:, ncp.newaxis].T if vsvp_a.size > 1 else vsvp_a

    G1 = 1.0 / (2.0 * ncp.cos(theta) ** 2) + 0 * vsvp_a
    G2 = -4.0 * vsvp_a**2 * ncp.sin(theta) ** 2
    G3 = 0.5 - 2.0 * vsvp_a**2 * ncp.sin(theta) ** 2

    return G1, G2, G3


def fatti(
    theta: NDArray,
    vsvp: float | NDArray,
    n: int = 1,
) -> tuple[NDArray, NDArray, NDArray]:
    r"""Three terms Fatti approximation.

    Computes the coefficients of the three terms Fatti approximation
    for a set of angles and a constant or variable VS/VP ratio.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees
    vsvp : :obj:`numpy.ndarray` or :obj:`float`
        :math:`V_S/V_P` ratio
    n : :obj:`int`, optional
        Number of samples (if ``vsvp`` is a scalar)

    Returns
    -------
    G1 : :obj:`numpy.ndarray`
        First coefficient of three terms Smith-Gidlow approximation
        :math:`[n_{\theta}  \times  n_\text{vsvp}]`
    G2 : :obj:`numpy.ndarray`
        Second coefficient of three terms Smith-Gidlow approximation
        :math:`[n_{\theta}  \times  n_\text{vsvp}]`
    G3 : :obj:`numpy.ndarray`
        Third coefficient of three terms Smith-Gidlow approximation
        :math:`[n_{\theta}  \times  n_\text{vsvp}]`

    Notes
    -----
    The three terms Fatti approximation [1]_, [2]_, is used to compute the reflection
    coefficient as linear combination of contrasts in :math:`\text{AI},`
    :math:`\text{SI}`, and :math:`\rho.` More specifically:

    .. math::
        R(\theta) = G_1(\theta) \frac{\Delta \text{AI}}{\bar{\text{AI}}} + G_2(\theta)
        \frac{\Delta \text{SI}}{\overline{\text{SI}}} +
        G_3(\theta) \frac{\Delta \rho}{\overline{\rho}}

    where

    .. math::
        \begin{aligned}
        G_1(\theta) &= 0.5 (1 + \tan^2 \theta),\\
        G_2(\theta) &= -4 (V_S/V_P)^2 \sin^2 \theta,\\
        G_3(\theta) &= 0.5 \left(4 (V_S/V_P)^2 \sin^2 \theta - \tan^2 \theta\right),\\
        \frac{\Delta \text{AI}}{\overline{\text{AI}}} &= 2 \frac{\text{AI}_2-\text{AI}_1}{\text{AI}_2+\text{AI}_1},\\
        \frac{\Delta \text{SI}}{\overline{\text{SI}}} &= 2 \frac{\text{SI}_2-\text{SI}_1}{\text{SI}_2+\text{SI}_1},\\
        \frac{\Delta \rho}{\overline{\rho}} &= 2 \frac{\rho_2-\rho_1}{\rho_2+\rho_1}.
        \end{aligned}

    .. [1] https://www.subsurfwiki.org/wiki/Fatti_equation

    .. [2] Jan L. Fatti, George C. Smith, Peter J. Vail, Peter J. Strauss, and Philip R. Levitt, (1994),
       "Detection of gas in sandstone reservoirs using AVO analysis: A 3-D seismic case history using the
       Geostack technique," Geophysics 59: 1362-1376.

    """
    ncp = get_array_module(theta)

    theta = ncp.deg2rad(theta)
    vsvp_a = vsvp * ncp.ones(n) if isinstance(vsvp, (int, float, np.number)) else vsvp

    theta = theta[:, ncp.newaxis] if vsvp_a.size > 1 else theta
    vsvp_a = vsvp_a[:, ncp.newaxis].T if vsvp_a.size > 1 else vsvp_a

    G1 = 0.5 * (1 + ncp.tan(theta) ** 2) + 0 * vsvp_a
    G2 = -4 * vsvp_a**2 * ncp.sin(theta) ** 2
    G3 = 0.5 * (4 * vsvp_a**2 * ncp.sin(theta) ** 2 - ncp.tan(theta) ** 2)

    return G1, G2, G3


def ps(
    theta: NDArray,
    vsvp: float | NDArray,
    n: int = 1,
) -> tuple[NDArray, NDArray, NDArray]:
    r"""PS reflection coefficient

    Computes the coefficients for the PS approximation
    for a set of angles and a constant or variable VS/VP ratio.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees
    vsvp : :obj:`numpy.ndarray` or :obj:`float`
        :math:`V_S/V_P` ratio
    n : :obj:`int`, optional
        Number of samples (if ``vsvp`` is a scalar)

    Returns
    -------
    G1 : :obj:`numpy.ndarray`
        First coefficient for VP :math:`[n_{\theta}  \times  n_\text{vsvp}]`.
        Since the PS reflection at zero angle is zero, this value is not used and is
        only available to ensure function signature compatibility with other
        linearization routines.
    G2 : :obj:`numpy.ndarray`
        Second coefficient for VS :math:`[n_{\theta}  \times  n_\text{vsvp}]`
    G3 : :obj:`numpy.ndarray`
        Third coefficient for density :math:`[n_{\theta}  \times  n_\text{vsvp}]`

    Notes
    -----
    The approximation in [1]_ is used to compute the PS
    reflection coefficient as linear combination of contrasts in
    :math:`V_P`, :math:`V_S`, and :math:`\rho.` More specifically:

    .. math::
        R(\theta) = G_2(\theta) \frac{\Delta V_S}{\bar{V_S}} + G_3(\theta)
        \frac{\Delta \rho}{\overline{\rho}}

    where

    .. math::
        \begin{aligned}
        G_2(\theta) &= -A \left\{4 (V_S/V_P)^2 \sin^2 \theta
            - 4(V_S/V_P) \cos \theta \cos \phi \right\},\\
        G_3(\theta) &= A \left\{1 - 2 (V_S/V_P)^2 \sin^2 \theta +
        2(V_S/V_P) \cos \theta \cos \phi\right\},\\
        A &= -\frac{V_P \tan \phi}{2 V_S},\\
        \frac{\Delta V_S}{\overline{V_S}} &= 2 \frac{V_{S,2}-V_{S,1}}{V_{S,2}+V_{S,1}},\\
        \frac{\Delta \rho}{\overline{\rho}} &= 2 \frac{\rho_2-\rho_1}{\rho_2+\rho_1}.
        \end{aligned}

    Note that :math:`\theta` is the P-incidence angle whilst :math:`\phi` is
    the S-reflected angle which is computed using Snell's law and the average
    :math:`V_S/V_P` ratio.

    .. [1] Donati, M., and Martin, N.W., "A comparison of approximations for
        the converted-wave reflection", CREWES Report, vol. 10. 1998.


    """
    ncp = get_array_module(theta)

    theta = ncp.deg2rad(theta)
    vsvp = vsvp * ncp.ones(n) if isinstance(vsvp, (int, float, np.number)) else vsvp

    theta = theta[:, ncp.newaxis] if vsvp.size > 1 else theta
    vsvp = vsvp[:, ncp.newaxis].T if vsvp.size > 1 else vsvp

    phi = ncp.arcsin(vsvp * ncp.sin(theta))

    A = -(ncp.tan(phi) / (2 * vsvp))
    G1 = 0.0 * ncp.sin(theta) + 0 * vsvp
    G2 = (
        A
        * (4 * vsvp * ncp.cos(theta) * ncp.cos(phi) - 4 * (vsvp * ncp.sin(theta)) ** 2)
        + 0 * vsvp
    )
    G3 = (
        A
        * (
            1
            - 2 * (vsvp * ncp.sin(theta)) ** 2
            + 2 * vsvp * ncp.cos(theta) * ncp.cos(phi)
        )
        + 0 * vsvp
    )

    return G1, G2, G3


@xp_capabilities(
    skip_backends=(("array_api_strict", "not yet tested with array_api_strict"),),
    reason="NumPy/CuPy/JAX AVO modelling via get_array_module",
)
class AVOLinearModelling(LinearOperator):
    r"""AVO Linearized modelling.

    Create operator to be applied to a combination of elastic parameters
    for generation of seismic pre-stack reflectivity.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Incident angles in degrees
    vsvp : :obj:`numpy.ndarray` or :obj:`float`
        :math:`V_S/V_P` ratio
    nt0 : :obj:`int`, optional
        Number of samples (if ``vsvp`` is a scalar)
    spatdims : :obj:`int` or :obj:`tuple`, optional
        Number of samples along spatial axis (or axes)
        (``None`` if only one dimension is available)
    linearization : `{"akirich", "fatti", "PS"}`, optional
        * "akirich": Aki-Richards. See :py:func:`pylops.avo.avo.akirichards`.

        * "fatti": Fatti. See :py:func:`pylops.avo.avo.fatti`.

        * "PS": PS. See :py:func:`pylops.avo.avo.ps`.

    dtype : :obj:`str`, optional
        Type of elements in input array.
    name : :obj:`str`, optional
        .. versionadded:: 2.0.0

        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    ntheta : :obj:`int`
        Number of angles.
    G : :obj:`numpy.ndarray`
        AVO coefficients of shape :math:`[n_{\theta}  \times  N \times  1 \times
        \ldots \times 1]` where :math:`N=2,\, 3` is the number of elastic
        parameters and the remaining dimensions are singleton dimensions
        to account for spatial axes.
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening.

        For example, ``x_reshaped = (Op.H * y.ravel()).reshape(Op.dims)``.
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening.

        For example, ``y_reshaped = (Op * x.ravel()).reshape(Op.dimsd)``.
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    NotImplementedError
        If ``linearization`` is not an implemented linearization

    Notes
    -----
    The AVO linearized operator performs a linear combination of three
    (or two) elastic parameters arranged in input vector :math:`\mathbf{m}`
    of size :math:`n_{t_0} \times N` to create the so-called seismic
    reflectivity:

    .. math::
        r(t, \theta, x, y) = \sum_{i=1}^N G_i(t, \theta) m_i(t, x, y) \qquad
        \forall \,t,\theta

    where :math:`N=2,\, 3`. Note that the reflectivity can be in 1d, 2d or 3d
    and ``spatdims`` contains the dimensions of the spatial axis (or axes)
    :math:`x` and :math:`y`.

    """

    def __init__(
        self,
        theta: NDArray,
        vsvp: float | NDArray = 0.5,
        nt0: int = 1,
        spatdims: int | tuple[int, ...] | None = None,
        linearization: Tavolinearization = "akirich",
        dtype: DTypeLike = "float64",
        name: str = "A",
    ) -> None:
        self.ncp = get_array_module(theta)

        self.nt0 = nt0 if isinstance(vsvp, (int, float, np.number)) else len(vsvp)
        self.ntheta = len(theta)
        self.spatdims = () if spatdims is None else _value_or_sized_to_tuple(spatdims)

        # Compute AVO coefficients
        if linearization == "akirich":
            Gs = akirichards(theta, vsvp, n=self.nt0)
        elif linearization == "fatti":
            Gs = fatti(theta, vsvp, n=self.nt0)
        elif linearization == "ps":
            Gs = ps(theta, vsvp, n=self.nt0)
        else:
            raise NotImplementedError(
                "%s not an available linearization..." % linearization
            )
        self.npars = len(Gs)
        spat = tuple(int(d) for d in self.spatdims)
        dims: tuple[int, ...] = (self.nt0, self.npars, *spat)
        dimsd: tuple[int, ...] = (self.nt0, self.ntheta, *spat)
        super().__init__(dtype=np.dtype(dtype), dims=dims, dimsd=dimsd, name=name)

        self.G = array_concat(
            [gs.astype(dtype).T[:, self.ncp.newaxis] for gs in Gs], axis=1
        )
        # add dimensions to G to account for horizontal axes
        for _ in range(len(self.spatdims)):
            self.G = self.G[..., np.newaxis]

    @reshaped
    def _matvec(self, x: NDArray) -> NDArray:
        return self.ncp.sum(self.G * x[:, :, self.ncp.newaxis], axis=1)

    @reshaped
    def _rmatvec(self, x: NDArray) -> NDArray:
        return self.ncp.sum(self.G * x[:, self.ncp.newaxis], axis=2)
