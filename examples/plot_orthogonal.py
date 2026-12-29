r"""
Orthogonal operators
====================
Several PyLops operators are orthogonal (or semi-orthogonal). The kind of
orthogonality is stored in their ``ortkind`` attribute:

- ``"full"``: :math:`\mathbf{A}^H\mathbf{A} = \mathbf{A}\mathbf{A}^H = \mathbf{I}`
  (e.g., :py:class:`pylops.signalprocessing.DCT`);
- ``"isometry"``: :math:`\mathbf{A}^H\mathbf{A} = \mathbf{I}`
  (e.g., :py:class:`pylops.Pad`);
- ``"coisometry"``: :math:`\mathbf{A}\mathbf{A}^H = \mathbf{I}`
  (e.g., :py:class:`pylops.Restriction`).

Such operators provide fast versions of some methods of
:py:class:`pylops.LinearOperator`. This example compares them with a generic
operator and shows how ``ortkind`` behaves when operators are combined.

"""

import matplotlib.pyplot as plt
import numpy as np

import pylops

plt.close("all")
np.random.seed(10)

###############################################################################
# Let's create three orthogonal operators of different kind, and a simple
# non-orthogonal one (a smoothing operator)

n = 101
iava = np.sort(np.random.permutation(n)[: n // 2])

DOp = pylops.signalprocessing.DCT(dims=n)
POp = pylops.Pad(dims=n, pad=(10, 10))
ROp = pylops.Restriction(dims=n, iava=iava)
SOp = pylops.Smoothing1D(nsmooth=5, dims=n)

for name, Op in (("DCT", DOp), ("Pad", POp), ("Restriction", ROp)):
    print(f"{name}: shape={Op.shape}, ortkind={Op.ortkind}")

###############################################################################
# We start with the ``lipschitz`` method, which returns the largest singular
# value of the operator. A generic operator estimates it iteratively, whilst an
# orthogonal operator simply returns 1.

print(f"Smoothing1D (estimated): {SOp.lipschitz():.3f}")
print(f"DCT (known): {DOp.lipschitz():.3f}")

###############################################################################
# Similarly, the ``cond`` method, which returns the condition number, requires
# estimating the largest and smallest eigenvalues for a generic operator. For an
# orthogonal operator, it is instead 1 (``"full"`` and ``"isometry"``) or
# infinity (``"coisometry"`` with more columns than rows).

print(f"Smoothing1D (estimated): {np.abs(SOp.cond()):.3e}")
print(f"DCT (known): {DOp.cond()}")
print(f"Pad (known): {POp.cond()}")
print(f"Restriction (known): {ROp.cond()}")

###############################################################################
# Finally, the ``/`` operator solves an inverse problem. A generic matrix-free
# operator does so with an iterative solver, whilst an orthogonal operator
# just applies its adjoint.

x = np.zeros(n)
x[n // 4 : n // 2] = 1.0
x[3 * n // 4] = -1.0

xinv_smooth = SOp / (SOp @ x)  # iterative solver
xinv_dct = DOp / (DOp @ x)  # adjoint

fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, xinv, title in zip(
    axs,
    (xinv_smooth, xinv_dct),
    ("Smoothing1D (iterative solver)", "DCT (adjoint)"),
    strict=True,
):
    ax.plot(x, "k", lw=3, label="true")
    ax.plot(xinv, "--r", label="inverted")
    ax.set_title(title)
    ax.legend()
plt.tight_layout()

###############################################################################
# Orthogonality is preserved when orthogonal operators are combined. Here we
# chain a restriction and a DCT, a typical compressive sensing operator that
# subsamples a signal that is sparse in the DCT domain.

Op = ROp @ DOp.H
print(f"Restriction @ DCT^H: ortkind={Op.ortkind}")
print(f"lipschitz={Op.lipschitz()}, cond={Op.cond()}")

###############################################################################
# Being a ``"coisometry"``, this operator has more unknowns than equations and
# ``/`` returns the minimum-norm solution, again by applying the adjoint

y = Op @ (DOp @ x)
xmin = DOp.H @ (Op / y)

plt.figure(figsize=(10, 3))
plt.plot(x, "k", lw=3, label="true")
plt.plot(iava, y, ".b", label="data")
plt.plot(xmin, "--r", label="minimum-norm")
plt.title("Restriction @ DCT^H")
plt.legend()
plt.tight_layout()

###############################################################################
# To conclude, let's see what happens to ``ortkind`` for other compositions.
# Note that combining an ``"isometry"`` with a ``"coisometry"``, or using a
# non-orthogonal operator (or a scalar whose modulus is not 1), loses
# orthogonality.

ROp1 = pylops.Restriction(dims=POp.shape[0], iava=np.arange(0, POp.shape[0], 2))

for name, Op in (
    ("DCT.H", DOp.H),
    ("Pad.H", POp.H),
    ("Restriction.H", ROp.H),
    ("-DCT", -DOp),
    ("DCT**2", DOp**2),
    ("Pad @ DCT", POp @ DOp),
    ("Restriction @ DCT", ROp @ DOp),
    ("BlockDiag([DCT, Pad])", pylops.BlockDiag([DOp, POp])),
    ("Restriction @ Pad", ROp1 @ POp),
    ("2 * DCT", 2 * DOp),
    ("Smoothing1D @ DCT", SOp @ DOp),
):
    print(f"{name}: ortkind={getattr(Op, 'ortkind', None)}")
