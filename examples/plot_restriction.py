"""
Restriction and Interpolation
=============================

This example shows how to use the :py:class:`pylops.Restriction` operator
to sample a certain input vector at desired locations ``iava``. Moreover,
we go one step further and use the :py:class:`pylops.signalprocessing.Interp`
operator to show how we can also sample values at locations that are not
exactly on the grid of the input vector.

As explained in the :ref:`sphx_glr_tutorials_solvers.py` tutorial, such
operators can be used as forward model in an inverse problem aimed at
interpolate irregularly sampled 1d or 2d signals onto a regular grid.
"""

import matplotlib.pyplot as plt
import numpy as np

import pylops

plt.close("all")
np.random.seed(10)

###############################################################################
# Let's create a signal of size ``nt`` and sampling ``dt`` that is composed
# of three sinusoids at frequencies ``freqs``.
nt = 200
dt = 0.004

freqs = [5.0, 3.0, 8.0]

t = np.arange(nt) * dt
x = np.zeros(nt)

for freq in freqs:
    x = x + np.sin(2 * np.pi * freq * t)

###############################################################################
# First of all, we subsample the signal at random locations and we retain 40%
# of the initial samples.
perc_subsampling = 0.4
ntsub = int(np.round(nt * perc_subsampling))

isample = np.arange(nt)
iava = np.sort(np.random.permutation(np.arange(nt))[:ntsub])

###############################################################################
# We then create the restriction and interpolation operators and display
# the original signal as well as the subsampled signal.

Rop = pylops.Restriction(
    nt,
    iava,
    dtype="float64",
)
NNop, iavann = pylops.signalprocessing.Interp(
    nt,
    iava + 0.4,
    kind="nearest",
    dtype="float64",
)
LIop, iavali = pylops.signalprocessing.Interp(
    nt,
    iava + 0.4,
    kind="linear",
    dtype="float64",
)
SIop, iavasi = pylops.signalprocessing.Interp(
    nt,
    iava + 0.4,
    kind="sinc",
    dtype="float64",
)
CuSIop, iavacusi = pylops.signalprocessing.Interp(
    nt,
    iava + 0.4,
    kind="cubic_spline",
    dtype="float64",
)

y = Rop * x
ynn = NNop * x
yli = LIop * x
ysi = SIop * x
ycusi = CuSIop * x
ymask = Rop.mask(x)

# Visualize data
fig = plt.figure(figsize=(15, 5))
plt.plot(isample, x, ".-k", lw=3, ms=10, label="all samples")
plt.plot(isample, ymask, ".g", ms=35, label="available samples")
plt.plot(iavann, ynn, ".r", ms=25, label="NN interp samples")
plt.plot(iavali, yli, ".m", ms=20, label="Linear interp samples")
plt.plot(iavasi, ysi, ".y", ms=15, label="Sinc interp samples")
plt.plot(
    iavasi,
    ysi,
    "cyan",
    linestyle="none",
    marker="D",
    ms=4,
    label="Cubic Spline interp samples",
)
plt.legend(loc="right")
plt.title("Data restriction")

subax = fig.add_axes([0.2, 0.2, 0.15, 0.6])
subax.plot(isample, x, ".-k", lw=3, ms=10)
subax.plot(isample, ymask, ".g", ms=35)
subax.plot(iavann, ynn, ".r", ms=25)
subax.plot(iavali, yli, ".m", ms=20)
subax.plot(iavasi, ysi, ".y", ms=15)
subax.plot(iavasi, ysi, "cyan", linestyle="none", marker="D", ms=4)
subax.set_xlim([120, 127])
subax.set_ylim([-0.5, 0.5])
plt.tight_layout()

###############################################################################
# Finally we show how the :py:class:`pylops.Restriction` and
# :py:class:`pylops.Interp` operators are not limited to one dimensional
# signals, but can be applied to sample locations of a specific
# axis of a multi-dimensional array.

# subsampling locations
nx, nt = 100, 50

x = np.random.normal(0, 1, (nx, nt))

perc_subsampling = 0.4
nxsub = int(np.round(nx * perc_subsampling))
iava = np.sort(np.random.permutation(np.arange(nx))[:nxsub])

Rop = pylops.Restriction((nx, nt), iava, axis=0, dtype="float64")
Sop = pylops.signalprocessing.Interp(
    (nx, nt), iava + 0.4, axis=0, kind="sinc", dtype="float64"
)[0]

yr = Rop * x
ys = Sop * x
ymaskr = Rop.H * ys
ymasks = Sop.H * ys

fig, axs = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
axs[0].imshow(x.T, cmap="gray")
axs[0].set_title("Model")
axs[0].axis("tight")
axs[1].imshow(yr.T, cmap="gray")
axs[1].set_title("Data")
axs[1].axis("tight")
axs[2].imshow(ymaskr.T, cmap="gray")
axs[2].set_title("Masked model (restr.)")
axs[2].axis("tight")
axs[3].imshow(ymasks.T, cmap="gray")
axs[3].set_title("Masked model (sinc)")
axs[3].axis("tight")
fig.tight_layout()

###############################################################################
# Differences from a shared baseline
# ----------------------------------
# Suppose each row is a survey and each column is a receiver. To compare
# every later survey with the first one, select the baseline repeatedly.
# Subtracting the two operators keeps the adjoint available without building
# a dense differencing matrix.

surveys = np.array([[10.0, 20.0], [11.0, 22.0], [13.0, 19.0], [12.0, 24.0]])
monitors = np.arange(1, len(surveys))
baseline = np.zeros_like(monitors)
Dop = pylops.Restriction(surveys.shape, monitors, axis=0) - pylops.Restriction(
    surveys.shape, baseline, axis=0
)
changes = Dop @ surveys
print("Changes by survey and receiver:\n", changes)

###############################################################################
# Each change contributes once to its own survey and once with the opposite
# sign to the baseline. The adjoint therefore **sums** all contributions at
# the repeated index. The first row below is [-6, -5], the negative column
# sums of the changes. Adding a constant to all surveys at a receiver leaves
# the changes unchanged, so the absolute baseline cannot be recovered.

print("Adjoint applied to the changes:\n", Dop.H @ changes)
