r"""
Conjugate gradient preconditioning
==================================
CG can converge slowly when the components of a linear system have very
different scales. Here we solve a weighted smoothing problem,
:math:`(W + L)x = y`, where :math:`W` is a positive diagonal matrix and
:math:`L` is a one-dimensional discrete Laplacian. A Jacobi preconditioner
multiplies each residual component by the reciprocal of the corresponding
diagonal entry of :math:`W + L`.

We use :py:func:`pylops.optimization.basic.cg` to see how preconditioning
affects the number of iterations needed to recover a signal.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags

import pylops
from pylops.optimization.basic import cg

###############################################################################
# Create the data
# ---------------
# Start with a sine wave so we can compare the recovered signal with the
# original. The weights increase from 1 to 10,000 across the grid, while
# the Laplacian couples each sample to its nearest neighbors.

n = 200
grid = np.linspace(0.0, 1.0, n)
weights = np.logspace(0.0, 4.0, n)
A = diags([-np.ones(n - 1), weights + 2.0, -np.ones(n - 1)], [-1, 0, 1])
Aop = pylops.MatrixMult(A)
x = np.sin(2.0 * np.pi * grid)
y = Aop @ x

###############################################################################
# Solve with and without preconditioning
# --------------------------------------
# First run CG with its default identity preconditioner. For the second
# solve, pass the reciprocal diagonal of :math:`W + L` as ``M``. This scales
# the residual before CG updates its search direction. Both runs use the
# same data, tolerance and iteration limit.

xcg, ncg, costcg = cg(Aop, y, niter=4 * n, tol=1e-16)
M = pylops.Diagonal(1.0 / A.diagonal())
xpcg, npcg, costpcg = cg(Aop, y, M=M, niter=4 * n, tol=1e-16)
print(f"CG iterations: {ncg}")
print(f"Preconditioned CG iterations: {npcg}")

###############################################################################
# Compare the solutions and residuals
# -----------------------------------
# The two solutions overlap on the left. On the right, divide each residual
# norm by its initial value to compare convergence. Both histories measure
# the residual of the original system, :math:`y - (W + L)x`.

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(grid, x, "k", label="Original")
axs[0].plot(grid, xcg, "--", label="CG")
axs[0].plot(grid, xpcg, ":", label="Preconditioned CG")
axs[0].set_xlabel("Position")
axs[0].set_ylabel("Signal")
axs[0].legend()
axs[1].semilogy(costcg / costcg[0], label="CG")
axs[1].semilogy(costpcg / costpcg[0], label="Preconditioned CG")
axs[1].set_xlabel("Iteration")
axs[1].set_ylabel("Relative residual norm")
axs[1].legend()
fig.tight_layout()
