r"""
Gravity modelling
=================
This example shows how to use the :py:class:`pylops.waveeqprocessing.Gravity`
operator to model the vertical component of the gravitational attraction
produced by a 3-dimensional density contrast model.

The subsurface is divided into rectangular voxels of constant density, and the
contribution of each voxel to each receiver is computed on-the-fly without
ever storing the kernel of the operator.
"""

import matplotlib.pyplot as plt
import numpy as np

import pylops

plt.close("all")

###############################################################################
# Let's start by creating a density contrast model (in :math:`g/cm^3`) with a
# dense, shallow block and a light, deeper one. The axes contain the
# centres of the voxels (in :math:`m`), with depth positive downwards.
ny, nx, nz = 24, 30, 12
dy, dx, dz = 50.0, 50.0, 50.0
y = np.arange(ny) * dy
x = np.arange(nx) * dx
z = (np.arange(nz) + 0.5) * dz

rho = np.zeros((ny, nx, nz))
rho[8:14, 5:11, 2:5] = 0.4
rho[10:18, 18:26, 4:9] = -0.3

###############################################################################
# Receivers are placed on a regular grid at the top of the model (:math:`z=0`).
# We can now create the operator and model the data (in :math:`mGal`).
nry, nrx = 20, 25
ry = np.linspace(y[0], y[-1], nry)
rx = np.linspace(x[0], x[-1], nrx)
ryy, rxx = np.meshgrid(ry, rx, indexing="ij")
recs = np.vstack((ryy.ravel(), rxx.ravel(), np.zeros(nry * nrx)))

Gop = pylops.waveeqprocessing.Gravity(z, x, y, recs, kind="prism", engine="numba")
gz = (Gop @ rho).reshape(nry, nrx)

print(Gop)
print(f"Model size: {Gop.dims}, Data size: {Gop.dimsd}")

###############################################################################
# By default, the exact response of a rectangular prism is used for each
# voxel. Alternatively, the mass of each voxel can be concentrated at its
# centre: this is cheaper to compute, but less accurate when the receivers are
# close to the anomalies.
Gpop = pylops.waveeqprocessing.Gravity(z, x, y, recs, kind="point", engine="numba")
gzpoint = (Gpop @ rho).reshape(nry, nrx)

iy = 12
extent = (x[0], x[-1], y[-1], y[0])
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
im = axs[0].imshow(
    rho[iy].T,
    cmap="RdBu_r",
    vmin=-0.4,
    vmax=0.4,
    extent=(x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2),
)
axs[0].set_title(f"Density contrast (y={y[iy]:.0f} m)")
axs[0].set_ylabel("z [m]")
fig.colorbar(im, ax=axs[0], label=r"$g/cm^3$", shrink=0.7)
vmax = np.abs(gz).max()
im = axs[1].imshow(gz, cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=extent)
axs[1].set_title(r"$g_z$ (prism)")
axs[1].set_ylabel("y [m]")
fig.colorbar(im, ax=axs[1], label="mGal", shrink=0.7)
diff = gz - gzpoint
vmax = np.abs(diff).max()
im = axs[2].imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=extent)
axs[2].set_title("Prism - point")
axs[2].set_ylabel("y [m]")
fig.colorbar(im, ax=axs[2], label="mGal", shrink=0.7)
for ax in axs:
    ax.set_xlabel("x [m]")
    ax.axis("tight")
plt.tight_layout()

###############################################################################
# So far we have assumed a flat surface. To account for topography, the depth axis
# is extended above :math:`z=0` up to the highest point of the surface, and
# each receiver is given its own depth. Let's consider a hill on top of the shallow
# block, and use thinner voxels to better approximate its shape.
nair = 6
dzt = dz / 2
zt = (np.arange(2 * nz + nair) - nair + 0.5) * dzt
rhot = np.concatenate((np.zeros((ny, nx, nair)), np.repeat(rho, 2, axis=-1)), axis=-1)

yy, xx = np.meshgrid(y, x, indexing="ij")
topo = -150.0 * np.exp(-((xx - 400.0) ** 2 + (yy - 550.0) ** 2) / (2 * 200.0**2))

###############################################################################
# Voxels whose centre is above the surface are filled with air. As the surface is
# approximated by a staircase, we place one receiver at the top of the first
# voxel below the surface in each column.
active = zt > topo[..., np.newaxis]
ztop = zt[np.argmax(active, axis=-1)] - dzt / 2
recst = np.vstack((yy.ravel(), xx.ravel(), ztop.ravel()))

###############################################################################
# The voxels in the air can be removed from the model by combining the operator
# with :py:class:`pylops.Restriction`: the resulting operator acts only on the
# voxels below the surface.
Gtop = pylops.waveeqprocessing.Gravity(zt, x, y, recst, engine="numba")
Rop = pylops.Restriction(ny * nx * len(zt), np.flatnonzero(active))
Gactop = Gtop @ Rop.H
gzt = (Gactop @ rhot[active]).reshape(ny, nx)

print(f"Number of voxels: {Gtop.shape[1]}, below the surface: {Gactop.shape[1]}")

###############################################################################
# We compare the data with that of receivers at the same horizontal locations, but
# placed on a flat surface at :math:`z=0`. Since the density contrast of the hill is
# zero (as in the case of terrain-corrected data), the only effect of the topography is
# to move the receivers away from the blocks, which reduces the anomaly of the
# shallow one.
recsflat = np.vstack((yy.ravel(), xx.ravel(), np.zeros(ny * nx)))
Gflatop = pylops.waveeqprocessing.Gravity(zt, x, y, recsflat, engine="numba")
gzflat = (Gflatop @ rhot).reshape(ny, nx)

iy = 11
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
im = axs[0].imshow(
    np.where(active, rhot, np.nan)[iy].T,
    cmap="RdBu_r",
    vmin=-0.4,
    vmax=0.4,
    extent=(x[0] - dx / 2, x[-1] + dx / 2, zt[-1] + dzt / 2, zt[0] - dzt / 2),
)
axs[0].plot(x, topo[iy], "k", lw=1, label="Topography")
axs[0].plot(x, ztop[iy], "vg", ms=4, label="Receivers")
axs[0].legend(loc="lower left", fontsize=8)
axs[0].set_facecolor("lightgray")
axs[0].set_title(f"Density contrast (y={y[iy]:.0f} m)")
axs[0].set_ylabel("z [m]")
fig.colorbar(im, ax=axs[0], label=r"$g/cm^3$", shrink=0.7)
for ax, data, title in (
    (axs[1], gzt, r"$g_z$ (topography)"),
    (axs[2], gzt - gzflat, "Topography - flat"),
):
    vmax = np.abs(data).max()
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=extent)
    ax.contour(x, y, topo, levels=[-125, -75, -25], colors="k", linewidths=0.7)
    ax.set_title(title)
    ax.set_ylabel("y [m]")
    fig.colorbar(im, ax=ax, label="mGal", shrink=0.7)
for ax in axs:
    ax.set_xlabel("x [m]")
    ax.axis("tight")
plt.tight_layout()

###############################################################################
# See the :ref:`sphx_glr_tutorials_gravity.py` tutorial for how to invert the data.
