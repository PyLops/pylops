r"""
23. Gravity inversion
=====================
This tutorial shows how to use the :py:class:`pylops.waveeqprocessing.Gravity`
operator to estimate a 3-dimensional density contrast model from the vertical
component of the gravitational attraction measured at the surface.

This is a severely ill-posed problem: there are many more voxels than data, and
infinitely many density models explain the same data equally well. The solution
is therefore largely driven by the prior information included in the inversion.
Here we compare three strategies of increasing complexity:

- smoothness, by means of a Laplacian regularization;
- depth weighting, to counteract the decay of the kernel with depth;
- depth weighting and blockiness, by means of a sparsity-promoting inversion.
"""

import matplotlib.pyplot as plt
import numpy as np

import pylops

plt.close("all")
np.random.seed(0)

###############################################################################
# Let's start by creating a density contrast model (in :math:`g/cm^3`) with a
# dense, shallow block and a light, deeper one.
ny, nx, nz = 16, 20, 8
dy, dx, dz = 75.0, 75.0, 75.0
y = np.arange(ny) * dy
x = np.arange(nx) * dx
z = (np.arange(nz) + 0.5) * dz

rho = np.zeros((ny, nx, nz))
rho[5:9, 3:7, 1:4] = 0.4
rho[6:12, 12:17, 3:6] = -0.3

###############################################################################
# We can now define the receivers, create the operator, and model the data (in
# :math:`mGal`), to which we add some random noise.
nry, nrx = 16, 20
ry = np.linspace(y[0], y[-1], nry)
rx = np.linspace(x[0], x[-1], nrx)
ryy, rxx = np.meshgrid(ry, rx, indexing="ij")
recs = np.vstack((ryy.ravel(), rxx.ravel(), np.zeros(nry * nrx)))

Gop = pylops.waveeqprocessing.Gravity(z, x, y, recs, engine="numba")

sigma = 5e-3
gz = Gop @ rho
gznoise = gz + np.random.normal(0, sigma, gz.shape)

###############################################################################
# In the first inversion, we simply look for a smooth model:
#
# .. math::
#     J = \|\mathbf{d} - \mathbf{G} \boldsymbol\rho\|_2^2 +
#     \epsilon^2 \|\nabla^2 \boldsymbol\rho\|_2^2
#
# where :math:`\mathbf{G}` is the gravity modelling operator and
# :math:`\nabla^2` is the Laplacian operator. In this and in the following
# inversions, the regularization weights are chosen such that the standard deviation
# of the residual is close to that of the noise.
Lapop = pylops.Laplacian(
    Gop.dims, axes=(0, 1, 2), weights=(1, 1, 1), sampling=(1, 1, 1)
)
rholap = pylops.optimization.leastsquares.regularized_inversion(
    Gop, gznoise, [Lapop], epsRs=[0.5], **dict(iter_lim=50)
)[0]
rholap = rholap.reshape(Gop.dims)

###############################################################################
# As the kernel decays with depth, the data can always be explained with the least
# effort by placing density close to the surface. Depth weighting compensates for this
# by penalizing shallow voxels more than deep ones with the following weights:
#
# .. math::
#     w(z) = \left( \frac{z}{z_0} \right)^{-\beta/2}
#
# where :math:`\beta=2`, such that :math:`w^2(z)` (which appears in the squared
# norm below) matches the :math:`1/r^2` decay of the gravity kernel. Given
# :math:`\mathbf{W}=diag(w(z))`, we minimize
#
# .. math::
#     J = \|\mathbf{d} - \mathbf{G} \boldsymbol\rho\|_2^2 +
#     \epsilon^2 (\|\mathbf{W} \boldsymbol\rho\|_2^2 +
#     \|\nabla^2 \mathbf{W} \boldsymbol\rho\|_2^2)
#
# In practice, we solve for :math:`\mathbf{p} = \mathbf{W} \boldsymbol\rho`, which also
# improves the conditioning of the problem. Note that the first regularization
# term is needed here: the Laplacian does not penalize models that grow linearly with
# depth, and depth weighting would otherwise push the anomalies to the
# bottom of the model.
beta = 2.0
w = np.broadcast_to((z / z[0]) ** (-beta / 2), Gop.dims)
Wop = pylops.Diagonal(w)
Winvop = pylops.Diagonal(1.0 / w)
Iop = pylops.Identity(ny * nx * nz)

pdw = pylops.optimization.leastsquares.regularized_inversion(
    Gop @ Winvop, gznoise, [Iop, Lapop], epsRs=[0.5, 0.5], **dict(iter_lim=50)
)[0]
rhodw = (Winvop @ pdw.ravel()).reshape(Gop.dims)

###############################################################################
# Finally, we assume that the subsurface is composed of a few, compact bodies of
# constant density. This is obtained by promoting sparsity in both the model
# and its first derivatives along the three axes (anisotropic total variation):
#
# .. math::
#     J = \frac{1}{2} \|\mathbf{d} - \mathbf{G} \boldsymbol\rho\|_2^2 +
#     \epsilon_{TV}^2 \sum_{i=y,x,z} \|\mathbf{W} \nabla_i \boldsymbol\rho\|_1 +
#     \epsilon_{1}^2 \|\mathbf{W} \boldsymbol\rho\|_1
#
# which is solved with the Split Bregman algorithm, once again for
# :math:`\mathbf{p}`.
Dops = [
    pylops.FirstDerivative(Gop.dims, axis=axis, kind="forward", edge=False)
    for axis in range(3)
]
ptv = pylops.optimization.sparsity.splitbregman(
    Gop @ Winvop,
    gznoise,
    [Wop @ Dop @ Winvop for Dop in Dops] + [Iop],
    niter_outer=50,
    niter_inner=1,
    epsRL1s=[0.05, 0.05, 0.05, 0.08],
    lambdaRL1s=[0.2, 0.2, 0.2, 0.2],
    tol=1e-6,
    kwargs_solver=dict(iter_lim=10),
)[0]
rhotv = (Winvop @ ptv.ravel()).reshape(Gop.dims)

###############################################################################
# Despite being very different from each other (see below), the three models explain
# the data almost equally well, with residuals whose standard deviation is close to that
# of the noise. The smooth models leave a weak imprint of the shallow block in the
# residual, as they cannot reproduce its sharp edges.
rhos = {
    "Laplacian": rholap,
    "Depth weighting": rhodw,
    "Depth weighting + blocky": rhotv,
}

print(f"Noise std: {sigma:.4f} mGal")
for title, model in rhos.items():
    res = np.std(gznoise - Gop @ model)
    err = np.linalg.norm(model - rho) / np.linalg.norm(rho)
    print(f"{title}: residual std {res:.4f} mGal, relative model error {err:.2f}")

extent = (rx[0], rx[-1], ry[-1], ry[0])
vmax = np.abs(gznoise).max()
fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
for ax, data, title, clip in zip(
    axs,
    [gznoise] + [gznoise - Gop @ model for model in rhos.values()],
    ["Data"] + [f"Residual\n{title}" for title in rhos],
    [vmax] + [4 * sigma] * 3,
    strict=True,
):
    im = ax.imshow(
        data.reshape(nry, nrx),
        cmap="RdBu_r",
        vmin=-clip,
        vmax=clip,
        extent=extent,
        aspect="auto",
    )
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    fig.colorbar(im, ax=ax, label="mGal", shrink=0.7)
axs[0].set_ylabel("y [m]")
plt.tight_layout()

###############################################################################
# We conclude by comparing the true and estimated models along two slices, both
# crossing the two blocks (whose outline is shown in black):
#
# - with the Laplacian alone, the anomalies have the correct lateral position
#   but are placed at the surface;
# - with depth weighting, they are moved to a more realistic depth, but
#   remain smooth and extend well below the blocks;
# - with the addition of blockiness, we obtain two compact bodies, whose lateral
#   extent is well recovered. However, their densities and vertical extent still
#   differ from the true ones, as these trade off with each other in the data.
iy, iz = 7, 3
extentxy = (x[0] - dx / 2, x[-1] + dx / 2, y[-1] + dy / 2, y[0] - dy / 2)
extentxz = (x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2)
kwargs = dict(cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")

# corners (y, x, z) of the blocks
blocks = (((5, 3, 1), (9, 7, 4)), ((6, 12, 3), (12, 17, 6)))

# sphinx_gallery_thumbnail_number = 2
fig, axs = plt.subplots(
    2, 4, figsize=(18, 8), sharex=True, sharey="row", layout="constrained"
)
for icol, (title, model) in enumerate({"True": rho, **rhos}.items()):
    axs[0, icol].imshow(model[..., iz], extent=extentxy, **kwargs)
    axs[0, icol].set_title(f"{title}\n(z={z[iz]:.0f} m)")
    im = axs[1, icol].imshow(model[iy].T, extent=extentxz, **kwargs)
    axs[1, icol].set_title(f"(y={y[iy]:.0f} m)")
    axs[1, icol].set_xlabel("x [m]")
    for (y0, x0, z0), (y1, x1, z1) in blocks:
        xblock = extentxy[0] + np.array([x0, x1, x1, x0, x0]) * dx
        yblock = extentxy[3] + np.array([y0, y0, y1, y1, y0]) * dy
        zblock = extentxz[3] + np.array([z0, z0, z1, z1, z0]) * dz
        axs[0, icol].plot(xblock, yblock, "k", lw=1.5)
        axs[1, icol].plot(xblock, zblock, "k", lw=1.5)
axs[0, 0].set_ylabel("y [m]")
axs[1, 0].set_ylabel("z [m]")
fig.colorbar(im, ax=axs, label=r"$g/cm^3$", shrink=0.7)
