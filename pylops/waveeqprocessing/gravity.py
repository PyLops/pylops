__all__ = ["Gravity"]


import logging
from collections.abc import Callable
from typing import Literal

import numpy as np

from pylops import LinearOperator
from pylops.utils import deps
from pylops.utils.backend import xp_capabilities
from pylops.utils.decorators import reshaped
from pylops.utils.typing import DTypeLike, NDArray, Tengine_nn

jit_message = deps.numba_import("the gravity module")

if jit_message is None:
    from numba import jit, prange
else:
    prange = range

logger = logging.getLogger(__name__)

# gravitational constant in mGal cm^3 / (g m), i.e. 6.6743e-11 m^3 / (kg s^2) times
# 1e3 (from g/cm^3 to kg/m^3) and 1e5 (from m/s^2 to mGal)
GAMMA = 6.6743e-3


@xp_capabilities(
    np_only=True,
    reason="uses NumPy/Numba kernels",
)
class Gravity(LinearOperator):
    r"""Gravity modelling operator.

    Voxel-based gravity modelling in 3-dimensional media. In forward mode, the vertical
    component of the gravitational attraction of a density (contrast) model is computed
    at a set of receivers. The kernel is never stored: it is evaluated on-the-fly every
    time the operator is applied in forward or adjoint mode.

    .. versionadded:: 2.10.0

    Parameters
    ----------
    z : :obj:`numpy.ndarray`
        Depth axis (centres of the voxels in m, positive downwards)
    x : :obj:`numpy.ndarray`
        Spatial axis (centres of the voxels in m)
    y : :obj:`numpy.ndarray`
        Additional spatial axis (centres of the voxels in m)
    recs : :obj:`numpy.ndarray`
        Receivers in array of size :math:`\lbrack 3 \times n_r \rbrack` (in m).
        The first axis should be ordered as ``y``, ``x``, ``z``.
    kind : :obj:`str`, optional
        Kernel used for each voxel: ``prism`` (exact response of a homogeneous
        rectangular prism) or ``point`` (point mass at the centre of the voxel). See
        Notes for more details.
    engine : :obj:`str`, optional
        Engine used for computations (``numpy`` or ``numba``).
    dtype : :obj:`str`, optional
        Type of elements in input array. Note that computations are always carried out
        in double precision, and only the output is cast to ``dtype``.
    name : :obj:`str`, optional
        Name of operator (to be used by :func:`pylops.utils.describe.describe`)

    Attributes
    ----------
    ny : :obj:`int`
        Number of voxels in ``y`` axis.
    nx : :obj:`int`
        Number of voxels in ``x`` axis.
    nz : :obj:`int`
        Number of voxels in ``z`` axis.
    nr : :obj:`int`
        Number of receivers.
    dims : :obj:`tuple`
        Shape of the array after the adjoint, but before flattening
        (:math:`n_y \times n_x \times n_z`).
    dimsd : :obj:`tuple`
        Shape of the array after the forward, but before flattening (:math:`n_r`).
    shape : :obj:`tuple`
        Operator shape.

    Raises
    ------
    ValueError
        If ``z``, ``x``, or ``y`` is not a regularly sampled, increasing axis with at
        least two samples.
    ValueError
        If ``recs`` is not a 2-dimensional array with 3 rows.
    ValueError
        If ``kind`` is neither ``prism`` nor ``point``.
    ValueError
        If ``kind="point"`` and a receiver coincides with the centre of a voxel, where
        the kernel is singular.
    ValueError
        If ``engine`` is neither ``numpy`` nor ``numba``.

    Notes
    -----
    The vertical component of the gravitational attraction (positive downwards) produced
    at :math:`\mathbf{x_r}=(x_r, y_r, z_r)` by a density contrast :math:`\rho(\mathbf{x})`
    is given by [1]_:

    .. math::
        g_z(\mathbf{x_r}) = \gamma \int_V \frac{z - z_r}{|\mathbf{x} - \mathbf{x_r}|^3}
        \rho(\mathbf{x}) \,\mathrm{d}\mathbf{x}

    where :math:`\gamma` is the gravitational constant. When the density is discretised
    into :math:`n_v=n_y n_x n_z` voxels, the integral becomes a sum:

    .. math::
        g_z(\mathbf{x}_{r,i}) = \gamma \sum_{j=1}^{n_v} K_{ij} \rho_j

    with density expressed in :math:`g/cm^3`, distances in :math:`m`, and data in
    :math:`mGal`. The adjoint applies the transpose of the kernel to the data:

    .. math::
        \rho_j = \gamma \sum_{i=1}^{n_r} K_{ij} g_z(\mathbf{x}_{r,i})

    Given the coordinates relative to the receiver :math:`(\bar{x}, \bar{y}, \bar{z}) =
    \mathbf{x} - \mathbf{x_r}` and :math:`r=\sqrt{\bar{x}^2+\bar{y}^2+\bar{z}^2}`,
    two kernels are available:

    * ``kind="point"``: the mass of the voxel is concentrated at its centre,

      .. math::
          K_{ij} = \Delta x \Delta y \Delta z \frac{\bar{z}}{r^3}

      This kernel is cheaper, but only accurate when receivers are at a distance
      of at least a few voxels from the model.

    * ``kind="prism"``: exact integral over the voxel [2]_, [3]_,

      .. math::
          K_{ij} = \sum_{p=1}^{2} \sum_{q=1}^{2} \sum_{s=1}^{2} (-1)^{p+q+s}
          F(\bar{x}_p, \bar{y}_q, \bar{z}_s)

      .. math::
          F(\bar{x}, \bar{y}, \bar{z}) =
          \bar{z} \arctan \left( \frac{\bar{x} \bar{y}}{\bar{z} r} \right)
          - \bar{x} \ln(\bar{y} + r) - \bar{y} \ln(\bar{x} + r)

      where the subscripts 1 and 2 refer to the lower and upper edges of the voxel along
      each axis. This kernel is finite everywhere, including on the boundary of
      and inside the voxels.

    As neighbouring voxels share their corners, for ``kind="prism"`` the function
    :math:`F` is evaluated only once for each of the :math:`(n_y+1)(n_x+1)(n_z+1)` nodes
    of the grid, and the alternating sum over the corners is applied to the
    model (forward) or to the output (adjoint) in the form of first-order differences.

    .. [1] Blakely, R.J. "Potential Theory in Gravity and Magnetic Applications",
       Cambridge University Press, 1995.

    .. [2] Nagy, D. "The gravitational attraction of a right rectangular prism",
       Geophysics, 31(2), pp. 362-371, 1966.

    .. [3] Plouff, D. "Gravity and magnetic fields of polygonal prisms and application
       to magnetic terrain corrections", Geophysics, 41(4), pp. 727-741, 1976.

    """

    def __init__(
        self,
        z: NDArray,
        x: NDArray,
        y: NDArray,
        recs: NDArray,
        kind: Literal["prism", "point"] = "prism",
        engine: Tengine_nn = "numpy",
        dtype: DTypeLike = "float64",
        name: str = "G",
    ) -> None:
        if kind not in ["prism", "point"]:
            msg = f"kind must be prism or point, got {kind}"
            raise ValueError(msg)

        # identify geometry (in double precision, irrespective of dtype)
        y, dy = self._check_axis(y, "y")
        x, dx = self._check_axis(x, "x")
        z, dz = self._check_axis(z, "z")
        self.ny, self.nx, self.nz = len(y), len(x), len(z)
        recs = np.asarray(recs, dtype=np.float64)
        if recs.ndim != 2 or recs.shape[0] != 3:
            msg = f"recs must have shape (3, nr), got {recs.shape}"
            raise ValueError(msg)
        self.recs = recs
        self.nr = recs.shape[1]
        self.kind = kind

        # define points where the kernel is evaluated (edges or centres of voxels)
        if kind == "prism":
            self._scale = GAMMA
            y, x, z = (
                np.append(ax - dax / 2.0, ax[-1] + dax / 2.0)
                for ax, dax in ((y, dy), (x, dx), (z, dz))
            )
        else:
            self._scale = GAMMA * dy * dx * dz
            if np.any(np.isin(recs[0], y) & np.isin(recs[1], x) & np.isin(recs[2], z)):
                msg = (
                    "receivers cannot coincide with the centre of a voxel "
                    "when kind='point', use kind='prism'"
                )
                raise ValueError(msg)
        self._y = y
        self._x, self._z = np.meshgrid(x, z, indexing="ij")

        super().__init__(
            dtype=dtype,
            dims=(self.ny, self.nx, self.nz),
            dimsd=(self.nr,),
            name=name,
        )
        self._register_multiplications(engine)

    @staticmethod
    def _check_axis(axis: NDArray, label: str) -> tuple[NDArray, float]:
        """Check that axis is regular and increasing, and return its sampling"""
        axis = np.asarray(axis, dtype=np.float64)
        if axis.ndim != 1 or len(axis) < 2:
            msg = f"{label} must be a 1-dimensional array with at least two samples"
            raise ValueError(msg)
        daxis = np.diff(axis)
        if daxis[0] <= 0 or not np.allclose(daxis, daxis[0], rtol=1e-3, atol=0.0):
            msg = f"{label} must be increasing and regularly sampled"
            raise ValueError(msg)
        return axis, float((axis[-1] - axis[0]) / (len(axis) - 1))

    @staticmethod
    def _prism_kernel(dy: float, dx: NDArray, dz: NDArray) -> NDArray:
        """Prism kernel at the nodes of a x-z plane"""
        dx2, dy2, dz2 = dx**2, dy**2, dz**2
        r = np.sqrt(dx2 + dy2 + dz2)
        # each term vanishes when its multiplier is zero (0/0 or log(0) otherwise)
        f = np.where(dz == 0.0, 0.0, dz * np.arctan(dx * dy / (dz * r)))
        # for a<=0, ln(a+r) = ln(r^2-a^2) - ln(|a|+r) avoids cancellation in a+r
        logy = np.log(abs(dy) + r)
        if dy <= 0.0:
            logy = np.log(dx2 + dz2) - logy
        f -= np.where(dx == 0.0, 0.0, dx * logy)
        if dy != 0.0:
            logx = np.log(np.abs(dx) + r)
            f -= dy * np.where(dx > 0.0, logx, np.log(dy2 + dz2) - logx)
        return f

    @staticmethod
    def _point_kernel(dy: float, dx: NDArray, dz: NDArray) -> NDArray:
        """Point mass kernel at the centres of the voxels of a x-z plane"""
        r2 = dx**2 + dy**2 + dz**2
        return dz / (r2 * np.sqrt(r2))

    @staticmethod
    def _grav_matvec(
        x: NDArray,
        y: NDArray,
        kernel: Callable[[float, NDArray, NDArray], NDArray],
        yy: NDArray,
        xx: NDArray,
        zz: NDArray,
        recs: NDArray,
    ) -> NDArray:
        for ir in prange(recs.shape[1]):
            dx = xx - recs[1, ir]
            dz = zz - recs[2, ir]
            for iy in range(len(yy)):
                y[ir] += np.sum(kernel(yy[iy] - recs[0, ir], dx, dz) * x[iy])
        return y

    @staticmethod
    def _grav_rmatvec(
        x: NDArray,
        y: NDArray,
        kernel: Callable[[float, NDArray, NDArray], NDArray],
        yy: NDArray,
        xx: NDArray,
        zz: NDArray,
        recs: NDArray,
    ) -> NDArray:
        for iy in prange(len(yy)):
            for ir in range(recs.shape[1]):
                dx = xx - recs[1, ir]
                dz = zz - recs[2, ir]
                y[iy] += kernel(yy[iy] - recs[0, ir], dx, dz) * x[ir]
        return y

    def _register_multiplications(self, engine: Tengine_nn) -> None:
        if engine not in ["numpy", "numba"]:
            msg = f"engine must be numpy or numba, got {engine}"
            raise ValueError(msg)
        self._kernel = (
            self._prism_kernel if self.kind == "prism" else self._point_kernel
        )
        if engine == "numba" and jit_message is None:
            # error_model="numpy" to allow for divisions by zero (handled in the kernel)
            numba_opts = dict(nopython=True, nogil=True, error_model="numpy")
            self._kernel = jit(**numba_opts)(self._kernel)
            self._gravity_matvec = jit(parallel=True, **numba_opts)(self._grav_matvec)
            self._gravity_rmatvec = jit(parallel=True, **numba_opts)(self._grav_rmatvec)
        else:
            if engine == "numba" and jit_message is not None:
                logger.warning(jit_message)
            self._gravity_matvec = self._grav_matvec
            self._gravity_rmatvec = self._grav_rmatvec

    @reshaped
    def _matvec(self, x: NDArray) -> NDArray:
        # use double precision as contributions from the corners largely cancel out
        x = x.astype(np.result_type(x.dtype, np.float64))
        if self.kind == "prism":
            for axis in range(3):
                x = -np.diff(x, axis=axis, prepend=0.0, append=0.0)
        y = np.zeros(self.nr, dtype=x.dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = self._gravity_matvec(
                x, y, self._kernel, self._y, self._x, self._z, self.recs
            )
        return (self._scale * y).astype(self.dtype)

    @reshaped
    def _rmatvec(self, x: NDArray) -> NDArray:
        # use double precision as contributions from the corners largely cancel out
        x = x.astype(np.result_type(x.dtype, np.float64))
        y = np.zeros((len(self._y), *self._x.shape), dtype=x.dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = self._gravity_rmatvec(
                x, y, self._kernel, self._y, self._x, self._z, self.recs
            )
        if self.kind == "prism":
            for axis in range(3):
                y = np.diff(y, axis=axis)
        return (self._scale * y).astype(self.dtype)
