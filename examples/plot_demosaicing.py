r"""
Demosaicing
===========
This example shows how to use the
:py:class:`pylops.signalprocessing.Demosaicing` operator to model the
acquisition of a colour image with a camera sensor equipped with a Bayer
colour filter array (CFA).

Every pixel of the sensor records a single colour value (R, G or B) and the
RGB image is therefore sampled into a single-channel mosaic. Here we apply the
operator (forward) to simulate the mosaic, and its adjoint to place the mosaic
values back into their colour channel.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import datasets

import pylops

plt.close("all")
np.random.seed(0)

###############################################################################
# Let's start by loading a colour image (channel-first) and applying the
# operator to create the Bayer mosaic. The adjoint places the mosaic values
# back in their colour channel, which allows us to visualize the CFA in colour.
x = (datasets.face()[::2, ::2].astype(np.float64) / 255.0).transpose(2, 0, 1)
_, ny, nx = x.shape

Dop = pylops.signalprocessing.Demosaicing((ny, nx), pattern="RGGB")
y = Dop @ x
xadj = Dop.H @ y

print(Dop)
print(f"Model size: {Dop.dims}, Data size: {Dop.dimsd}")

zy, zx = slice(40, 140), slice(240, 400)
fig, axs = plt.subplots(2, 3, figsize=(12, 7))
axs[0, 0].imshow(x.transpose(1, 2, 0))
axs[0, 0].set_title("Original")
axs[0, 1].imshow(y, cmap="gray")
axs[0, 1].set_title("Mosaic")
axs[0, 2].imshow(xadj.transpose(1, 2, 0))
axs[0, 2].set_title("Adjoint (colour-coded mosaic)")
axs[1, 0].imshow(x.transpose(1, 2, 0)[zy, zx], interpolation="nearest")
axs[1, 1].imshow(y[zy, zx], cmap="gray", interpolation="nearest")
axs[1, 2].imshow(xadj.transpose(1, 2, 0)[zy, zx], interpolation="nearest")
for ax in axs.ravel():
    ax.axis("off")
for ax in axs[1]:
    ax.set_title("Zoom")
plt.tight_layout()
