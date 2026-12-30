r"""
Conjugate gradient preconditioning
==================================
CG can converge slowly when the components of a linear system have very
different scales. Here we solve a weighted smoothing problem,
:math:`(\mathbf{W} + \mathbf{L})\mathbf{x} = \mathbf{y}`, where
:math:`\mathbf{W}` is a positive diagonal matrix and :math:`\mathbf{L}`
is a one-dimensional discrete Laplacian. A Jacobi preconditioner
multiplies each residual component by the reciprocal of the corresponding
diagonal entry of :math:`\mathbf{W} + \mathbf{L}`.

We use :py:func:`pylops.optimization.basic.cg` to see how preconditioning
affects the number of iterations needed to recover a signal.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags

import pylops

plt.close("all")

###############################################################################
# Let's start by creating the operator. The weights increase from 1 to 10,000
# across the grid, while the Laplacian couples each sample to its nearest
# neighbors. Moreover, we create a signal that is a sine wave across
# the grid and compute the data by applying the operator to the signal.

n = 200
grid = np.linspace(0.0, 1.0, n)
weights = np.logspace(0.0, 4.0, n)
A = diags([-np.ones(n - 1), weights + 2.0, -np.ones(n - 1)], [-1, 0, 1])
Aop = pylops.MatrixMult(A)

x = np.sin(2.0 * np.pi * grid)
y = Aop @ x

###############################################################################
# Next, we first run CG with its default identity preconditioner. For the second
# solve, we pass the reciprocal diagonal of :math:`\mathbf{W} + \mathbf{L}` as
# the preconditioner. This scales the residual before CG updates its search
# direction. Both runs use the same data, tolerance and iteration limit.

xcg, ncg, costcg = pylops.optimization.basic.cg(Aop, y, niter=4 * n, tol=1e-16)
M = pylops.Diagonal(1.0 / A.diagonal())
xpcg, npcg, costpcg = pylops.optimization.basic.cg(Aop, y, M=M, niter=4 * n, tol=1e-16)

print(f"CG iterations: {ncg}")
print(f"Preconditioned CG iterations: {npcg}")

###############################################################################
# Finally, we compare the solutions and residuals. Whilst at convergence the
# two solutions overlap, we can see that the preconditioned CG converges
# much faster than the non-preconditioned CG. Note that both histories measure
# the residual of the original system, i.e. the norm of
# :math:`\mathbf{y} - (\mathbf{W} + \mathbf{L})\mathbf{x}`.

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(grid, x, "k", lw=2, label="Original")
axs[0].plot(grid, xcg, "--r", lw=2, label="CG")
axs[0].plot(grid, xpcg, ":b", lw=2, label="Preconditioned CG")
axs[0].set_xlabel("Position")
axs[0].legend()
axs[1].semilogy(costcg / costcg[0], "r", lw=2, label="CG")
axs[1].semilogy(costpcg / costpcg[0], "b", lw=2, label="Preconditioned CG")
axs[1].set_xlabel("Iteration")
axs[1].set_ylabel("Relative residual norm")
axs[1].legend()
fig.tight_layout()
