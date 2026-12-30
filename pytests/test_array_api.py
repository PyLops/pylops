import os
import subprocess
import sys

import pytest

_STRICT_SCRIPT = """
import numpy as np
import array_api_strict as xp
import array_api_extra.testing as xpt
import pylops
from pylops.utils import deps
from pylops.utils.backend import (
    array_namespace,
    array_swapaxes,
    xp_float_to_complex,
)

assert deps.array_api_enabled is True

# 1D real Diagonal
d = xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.float64)
x = xp.asarray([10.0, 20.0, 30.0, 40.0], dtype=xp.float64)
D = pylops.Diagonal(d, dtype=np.float64)

assert array_namespace(d) is xp
assert xp_float_to_complex(xp.float32, xp) == xp.complex64

y = D @ x
xpt.assert_close(y, xp.asarray([10.0, 40.0, 90.0, 160.0], dtype=xp.float64), xp=xp)

x_adj = D.H @ y
xpt.assert_close(x_adj, xp.asarray([10.0, 80.0, 270.0, 640.0], dtype=xp.float64), xp=xp)

# matmat
X = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=xp.float64)
Y = D @ X
xpt.assert_close(Y, d[:, None] * X, xp=xp)

# matrix() and todense()
expected_diag = xp.asarray(np.diag([1.0, 2.0, 3.0, 4.0]), dtype=xp.float64)
xpt.assert_close(D.matrix(), expected_diag, xp=xp)
xpt.assert_close(D.todense(), expected_diag, xp=xp)

# 1D complex Diagonal
dc = xp.asarray([1.0 + 2.0j, 3.0 - 4.0j], dtype=xp.complex128)
xc = xp.asarray([2.0 - 1.0j, 1.0 + 1.0j], dtype=xp.complex128)
Dc = pylops.Diagonal(dc, dtype=np.complex128)
xpt.assert_close(Dc @ xc, dc * xc, xp=xp)
xpt.assert_close(Dc.H @ xc, xp.conj(dc) * xc, xp=xp)

# ND broadcasting Diagonal
d2 = xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64)
x2 = xp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=xp.float64)
D2 = pylops.Diagonal(d2, dims=(2, 3), axis=1, dtype=np.float64)
xpt.assert_close(D2 @ x2, x2 * d2[None, :], xp=xp)

# Backend helpers
assert array_swapaxes(x2, 0, 1).shape == (3, 2)

# Mixing mismatched array namespaces must raise TypeError (no silent transfer)
try:
    _ = D @ np.array([1.0, 2.0, 3.0, 4.0])
except TypeError:
    pass
else:
    raise AssertionError("Expected TypeError when mixing array_api_strict and numpy")

# Solvers: CG, CGLS, LSQR with array_api_strict
from pylops.optimization.cls_basic import CG, CGLS, LSQR

x_true = xp.asarray([1.0, -2.0, 3.0, -4.0], dtype=xp.float64)
y_data = D @ x_true
x0 = xp.zeros(4, dtype=xp.float64)

cg = CG(D)
x_cg = cg.solve(y=y_data, x0=x0, niter=10, tol=1e-10, show=True)[0]
xpt.assert_close(x_cg, x_true, atol=1e-6, xp=xp)

cgls = CGLS(D)
x_cgls = cgls.solve(y=y_data, x0=x0, niter=10, tol=1e-10, show=True)[0]
xpt.assert_close(x_cgls, x_true, atol=1e-6, xp=xp)

lsqr = LSQR(D)
x_lsqr, *_, var_lsqr, _ = lsqr.solve(y=y_data, x0=x0, niter=10, calc_var=True, show=True)
assert type(var_lsqr) is type(x_true)
xpt.assert_close(x_lsqr, x_true, atol=1e-6, xp=xp)

# Complex CG (on HPD operator Dc.H @ Dc) and CGLS (directly on Dc)
DcH_Dc = Dc.H @ Dc
yc_hpd = DcH_Dc @ xc
x_cgc = CG(DcH_Dc).solve(y=yc_hpd, niter=10, tol=1e-10, show=True)[0]
xpt.assert_close(x_cgc, xc, atol=1e-6, xp=xp)

yc_data = Dc @ xc
x_cglsc = CGLS(Dc).solve(y=yc_data, niter=10, tol=1e-10, show=True)[0]
xpt.assert_close(x_cglsc, xc, atol=1e-6, xp=xp)

# Core basicoperators: Zero, Identity, MatrixMult, FirstDerivative, SecondDerivative
from pylops.basicoperators import (
    FirstDerivative,
    Identity,
    MatrixMult,
    Restriction,
    SecondDerivative,
    Zero,
)

Z = Zero(4, 3, dtype=np.float64)
xz = xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64)
xpt.assert_close(Z @ xz, xp.zeros(4, dtype=xp.float64), xp=xp)
xpt.assert_close(Z.H @ xp.ones(4, dtype=xp.float64), xp.zeros(3, dtype=xp.float64), xp=xp)

I_same = Identity(4, dtype=np.float64, inplace=False)
xpt.assert_close(I_same @ x, x, xp=xp)
I_pad = Identity(5, 3, dtype=np.float64)
xpt.assert_close(
    I_pad @ xz, xp.asarray([1.0, 2.0, 3.0, 0.0, 0.0], dtype=xp.float64), xp=xp
)
xpt.assert_close(
    I_pad.H @ xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=xp.float64), xz, xp=xp
)

A = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=xp.float64)
MM = MatrixMult(A, dtype=np.float64)
xmm = xp.asarray([2.0, -1.0], dtype=xp.float64)
xpt.assert_close(MM @ xmm, xp.matmul(A, xmm), xp=xp)
ymm = xp.asarray([1.0, 0.0, -1.0], dtype=xp.float64)
xpt.assert_close(MM.H @ ymm, xp.matmul(A.T, ymm), xp=xp)

Ac = xp.asarray([[1.0 + 1.0j, 2.0], [3.0, 4.0 - 2.0j]], dtype=xp.complex128)
MMc = MatrixMult(Ac, dtype=np.complex128)
xpt.assert_close(MMc @ xc, xp.matmul(Ac, xc), xp=xp)
xpt.assert_close(MMc.H @ xc, xp.conj(xp.matmul(Ac.T, xp.conj(xc))), xp=xp)

xd = xp.asarray([0.0, 1.0, 4.0, 9.0, 16.0], dtype=xp.float64)
for kind in ("forward", "centered", "backward"):
    D1 = FirstDerivative(5, kind=kind, dtype=np.float64)
    y1 = D1 @ xd
    # Dot test: <D1 x, y> == <x, D1.H y>
    assert y1.dtype == xd.dtype and type(y1) is type(xd)
    yd = xp.asarray([1.0, -2.0, 3.0, -1.0, 2.0], dtype=xp.float64)
    lhs = xp.sum((D1 @ xd) * yd)
    rhs = xp.sum(xd * (D1.H @ yd))
    xpt.assert_close(lhs, rhs, atol=1e-12, xp=xp)

for kind in ("forward", "centered", "backward"):
    D2_op = SecondDerivative(6, kind=kind, dtype=np.float64)
    xd2 = xp.asarray([0.0, 1.0, 4.0, 9.0, 16.0, 25.0], dtype=xp.float64)
    yd2 = xp.asarray([1.0, -2.0, 3.0, -1.0, 2.0, -3.0], dtype=xp.float64)
    lhs2 = xp.sum((D2_op @ xd2) * yd2)
    rhs2 = xp.sum(xd2 * (D2_op.H @ yd2))
    xpt.assert_close(lhs2, rhs2, atol=1e-12, xp=xp)

# Composition operators: BlockDiag, HStack, VStack
from pylops.basicoperators import BlockDiag, HStack, VStack

BD = BlockDiag([D, Identity(3, dtype=np.float64)])
x_bd = xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=xp.float64)
y_bd = BD @ x_bd
xpt.assert_close(
    y_bd,
    xp.concat([D @ x_bd[:4], x_bd[4:]]),
    xp=xp,
)
xpt.assert_close(
    BD.H @ y_bd,
    xp.concat([D.H @ y_bd[:4], y_bd[4:]]),
    xp=xp,
)

HS = HStack([D, Identity(4, dtype=np.float64)])
x_hs = xp.asarray([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], dtype=xp.float64)
y_hs = HS @ x_hs
xpt.assert_close(y_hs, D @ x_hs[:4] + x_hs[4:], xp=xp)
xpt.assert_close(HS.H @ y_hs, xp.concat([D.H @ y_hs, y_hs]), xp=xp)

VS = VStack([D, Identity(4, dtype=np.float64)])
x_vs = xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.float64)
y_vs = VS @ x_vs
xpt.assert_close(y_vs, xp.concat([D @ x_vs, x_vs]), xp=xp)
xpt.assert_close(VS.H @ y_vs, D.H @ y_vs[:4] + y_vs[4:], xp=xp)

for op_cls in (BlockDiag, HStack, VStack):
    assert op_cls.__xp_capabilities__["np_only"] is False

# Sparsity solvers: ISTA and FISTA (real + complex, soft/hard/half)
from pylops.optimization.cls_sparsity import FISTA, ISTA

x_sp = xp.asarray([0.0, 2.0, 0.0, -3.0], dtype=xp.float64)
I_sp = Identity(4, dtype=np.float64)
y_sp = I_sp @ x_sp
for threshkind in ("soft", "hard", "half"):
    x_ista = ISTA(I_sp).solve(
        y=y_sp, niter=50, eps=0.05, alpha=0.5, threshkind=threshkind, show=True
    )[0]
    xpt.assert_close(x_ista, x_sp, atol=0.1, xp=xp)

x_fista = FISTA(I_sp).solve(
    y=y_sp, niter=50, eps=0.05, alpha=0.5, threshkind="soft", show=True
)[0]
xpt.assert_close(x_fista, x_sp, atol=0.1, xp=xp)

# Complex ISTA / FISTA
I_spc = Identity(2, dtype=np.complex128)
x_istac = ISTA(I_spc).solve(
    y=xc, niter=30, eps=0.01, alpha=0.5, threshkind="soft", show=False
)[0]
xpt.assert_close(x_istac, xc, atol=0.05, xp=xp)

for sp_cls in (ISTA, FISTA):
    assert sp_cls.__xp_capabilities__["np_only"] is False
    assert sp_cls.__xp_capabilities__["jax_jit"] is False
    assert sp_cls.__xp_capabilities__["allow_dask_compute"] is False

# Geometry / manipulation operators: Sum, Transpose, Symmetrize, Roll, Flip, Pad
from pylops.basicoperators import Flip, Pad, Roll, Sum, Symmetrize, Transpose

xg = xp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=xp.float64)
S = Sum(dims=(2, 3), axis=1, dtype=np.float64)
yg = S @ xg
xpt.assert_close(yg, xp.asarray([6.0, 15.0], dtype=xp.float64), xp=xp)
xpt.assert_close(
    S.H @ yg,
    xp.asarray([[6.0, 6.0, 6.0], [15.0, 15.0, 15.0]], dtype=xp.float64),
    xp=xp,
)

T_op = Transpose(dims=(2, 3), axes=(1, 0), dtype=np.float64)
xpt.assert_close(T_op @ xg, xg.T, xp=xp)
xpt.assert_close(T_op.H @ xg.T, xg, xp=xp)

Sym = Symmetrize(dims=(4,), dtype=np.float64)
xsym = xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.float64)
ysym = Sym @ xsym
xpt.assert_close(
    ysym, xp.asarray([4.0, 3.0, 2.0, 1.0, 2.0, 3.0, 4.0], dtype=xp.float64), xp=xp
)
xpt.assert_close(Sym.H @ ysym, xp.asarray([1.0, 4.0, 6.0, 8.0], dtype=xp.float64), xp=xp)

Rl = Roll(dims=(4,), shift=1, dtype=np.float64)
xpt.assert_close(Rl @ xsym, xp.asarray([4.0, 1.0, 2.0, 3.0], dtype=xp.float64), xp=xp)
xpt.assert_close(Rl.H @ (Rl @ xsym), xsym, xp=xp)

Fl = Flip(dims=(4,), dtype=np.float64)
xpt.assert_close(Fl @ xsym, xp.asarray([4.0, 3.0, 2.0, 1.0], dtype=xp.float64), xp=xp)
xpt.assert_close(Fl.H @ (Fl @ xsym), xsym, xp=xp)

Pd = Pad(dims=(2, 3), pad=((1, 0), (0, 2)), dtype=np.float64)
ypd = Pd @ xg
assert ypd.shape == (3, 5)
xpt.assert_close(Pd.H @ ypd, xg, xp=xp)

for op_cls in (Sum, Transpose, Symmetrize, Roll, Flip, Pad):
    assert op_cls.__xp_capabilities__["np_only"] is False

# Complex-part & composite operators: Conj, Real, Imag, Block, Gradient, Laplacian
from pylops.basicoperators import Block, Conj, Gradient, Imag, Laplacian, Real

Cj = Conj(2, dtype=np.complex128)
xpt.assert_close(Cj @ xc, xp.conj(xc), xp=xp)
xpt.assert_close(Cj.H @ xc, xp.conj(xc), xp=xp)

Rl_op = Real(2, dtype=np.complex128)
xpt.assert_close(Rl_op @ xc, xp.real(xc), xp=xp)
xpt.assert_close(Rl_op.H @ xp.real(xc), xp.real(xc) + 0j, xp=xp)

Im_op = Imag(2, dtype=np.complex128)
xpt.assert_close(Im_op @ xc, xp.imag(xc), xp=xp)
xpt.assert_close(Im_op.H @ xp.imag(xc), 1j * xp.imag(xc), xp=xp)

Blk = Block([[D, Identity(4, dtype=np.float64)], [Identity(4, dtype=np.float64), Zero(4, dtype=np.float64)]])
x_blk = xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=xp.float64)
y_blk = Blk @ x_blk
xpt.assert_close(y_blk, xp.concat([D @ x_blk[:4] + x_blk[4:], x_blk[:4]]), xp=xp)
xpt.assert_close(Blk.H @ y_blk, xp.concat([D.H @ y_blk[:4] + y_blk[4:], y_blk[:4]]), xp=xp)

G_op = Gradient(dims=(3, 4), dtype=np.float64)
x_gl = xp.reshape(xp.arange(12, dtype=xp.float64), (3, 4))
y_g_rand = xp.reshape(xp.arange(1, 25, dtype=xp.float64) * 0.25, (2, 3, 4))
y_g = G_op @ x_gl
assert y_g.shape == (2, 3, 4)
xpt.assert_close(
    xp.sum(y_g * y_g_rand),
    xp.sum(x_gl * (G_op.H @ y_g_rand)),
    atol=1e-12,
    xp=xp,
)

L_op = Laplacian(dims=(3, 4), dtype=np.float64)
y_gl_rand = xp.reshape(xp.arange(1, 13, dtype=xp.float64) * 0.5 - 2.0, (3, 4))
y_l = L_op @ x_gl
assert y_l.shape == (3, 4)
xpt.assert_close(
    xp.sum(y_l * y_gl_rand),
    xp.sum(x_gl * (L_op.H @ y_gl_rand)),
    atol=1e-12,
    xp=xp,
)

for op_cls in (Conj, Real, Imag, Block, Gradient, Laplacian):
    assert op_cls.__xp_capabilities__["np_only"] is False

# Remaining pure-array basicoperators: Kronecker, CausalIntegration, Regression, LinearRegression, DirectionalDerivative
from pylops.basicoperators import (
    CausalIntegration,
    FirstDirectionalDerivative,
    Kronecker,
    LinearRegression,
    Regression,
    SecondDirectionalDerivative,
)

K_op = Kronecker(D, Identity(2, dtype=np.float64), dtype=np.float64)
xk = xp.arange(8, dtype=xp.float64)
yk = K_op @ xk
assert yk.shape == (8,)
xpt.assert_close(xp.sum(yk * yk), xp.sum(xk * (K_op.H @ yk)), atol=1e-12, xp=xp)

for ci_kind in ("full", "half", "trapezoidal"):
    CI = CausalIntegration(dims=(5,), kind=ci_kind, dtype=np.float64)
    xci = xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=xp.float64)
    yci = xp.asarray([2.0, -1.0, 3.0, 0.5, -2.0], dtype=xp.float64)
    xpt.assert_close(
        xp.sum((CI @ xci) * yci), xp.sum(xci * (CI.H @ yci)), atol=1e-12, xp=xp
    )

t_reg = xp.asarray([0.0, 1.0, 2.0, 3.0], dtype=xp.float64)
Reg = Regression(t_reg, order=2, dtype=np.float64)
x_reg = xp.asarray([1.0, 2.0, 0.5], dtype=xp.float64)
y_reg = Reg @ x_reg
xpt.assert_close(y_reg, 1.0 + 2.0 * t_reg + 0.5 * t_reg**2, xp=xp)
xpt.assert_close(
    xp.sum(y_reg * y_reg), xp.sum(x_reg * (Reg.H @ y_reg)), atol=1e-12, xp=xp
)
LReg = LinearRegression(t_reg, dtype=np.float64)
x_lreg = xp.asarray([1.0, 2.0], dtype=xp.float64)
xpt.assert_close(LReg @ x_lreg, 1.0 + 2.0 * t_reg, xp=xp)

v_dir = xp.asarray([1.0, 0.0], dtype=xp.float64)
DD1 = FirstDirectionalDerivative(dims=(3, 4), v=v_dir, dtype=np.float64)
y_dd1 = DD1 @ x_gl
assert y_dd1.shape == (3, 4)
xpt.assert_close(
    xp.sum(y_dd1 * y_gl_rand),
    xp.sum(x_gl * (DD1.H @ y_gl_rand)),
    atol=1e-12,
    xp=xp,
)
DD2 = SecondDirectionalDerivative(dims=(3, 4), v=v_dir, dtype=np.float64)
y_dd2 = DD2 @ x_gl
assert y_dd2.shape == (3, 4)
xpt.assert_close(
    xp.sum(y_dd2 * y_gl_rand),
    xp.sum(x_gl * (DD2.H @ y_gl_rand)),
    atol=1e-12,
    xp=xp,
)

for op_cls in (
    Kronecker,
    CausalIntegration,
    Regression,
    LinearRegression,
    FirstDirectionalDerivative,
    SecondDirectionalDerivative,
):
    assert op_cls.__xp_capabilities__["np_only"] is False

# Final basicoperators: MemoizeOperator, FunctionOperator + capability tags
from pylops.basicoperators import (
    FunctionOperator,
    MemoizeOperator,
    Smoothing1D,
    Smoothing2D,
    SmoothingND,
    Spread,
    ToCupy,
)

Memo = MemoizeOperator(D, max_neval=4)
y_m1 = Memo @ x
y_m2 = Memo @ x
xpt.assert_close(y_m1, y_m2, xp=xp)
assert Memo.neval == 1
x_m1 = Memo.H @ y_m1
x_m2 = Memo.H @ y_m1
xpt.assert_close(x_m1, D.H @ y_m1, xp=xp)
xpt.assert_close(x_m1, x_m2, xp=xp)
assert Memo.neval == 2

Fop = FunctionOperator(lambda v: 2.0 * v, lambda v: 2.0 * v, 4, dtype=np.float64)
xpt.assert_close(Fop @ x, 2.0 * x, xp=xp)
xpt.assert_close(Fop.H @ x, 2.0 * x, xp=xp)

assert MemoizeOperator.__xp_capabilities__["np_only"] is False
assert FunctionOperator.__xp_capabilities__["np_only"] is False
assert ToCupy.__xp_capabilities__["np_only"] is True
assert Spread.__xp_capabilities__["np_only"] is True
for sm_cls in (Smoothing1D, Smoothing2D, SmoothingND):
    assert any(b == "array_api_strict" for b, _ in sm_cls.__xp_capabilities__["skip_backends"])

# Least-squares solvers: NormalEquationsInversion, RegularizedInversion, PreconditionedInversion
from pylops.optimization.cls_leastsquares import (
    NormalEquationsInversion,
    PreconditionedInversion,
    RegularizedInversion,
)

x_ne = NormalEquationsInversion(D).solve(
    y=y_data, Regs=[FirstDerivative(4, dtype=np.float64)], epsI=0.0, epsRs=[1e-6],
    niter=10, tol=1e-10,
)[0]
xpt.assert_close(x_ne, x_true, atol=1e-4, xp=xp)

x_reg_inv = RegularizedInversion(D).solve(
    y=y_data, Regs=[FirstDerivative(4, dtype=np.float64)], epsRs=[1e-6],
    niter=10, tol=1e-10,
)[0]
xpt.assert_close(x_reg_inv, x_true, atol=1e-4, xp=xp)

x_prec = PreconditionedInversion(D).solve(
    y=y_data, P=Identity(4, dtype=np.float64), niter=10, tol=1e-10,
)[0]
xpt.assert_close(x_prec, x_true, atol=1e-6, xp=xp)

for ls_cls in (NormalEquationsInversion, RegularizedInversion, PreconditionedInversion):
    assert ls_cls.__xp_capabilities__["np_only"] is False
    assert ls_cls.__xp_capabilities__["jax_jit"] is False
    assert ls_cls.__xp_capabilities__["allow_dask_compute"] is False

# IRLS and SplitBregman
from pylops.optimization.cls_sparsity import IRLS, SplitBregman

x_irls = IRLS(D).solve(
    y=y_data, nouter=5, epsI=1e-6, kind="model", niter=10, tol=1e-10
)[0]
xpt.assert_close(x_irls, x_true, atol=1e-3, xp=xp)

x_sb = SplitBregman(D).solve(
    y=y_data,
    RegsL1=[Identity(4, dtype=np.float64)],
    niter_outer=5,
    niter_inner=2,
    mu=1.0,
    epsRL1s=[1e-3],
    niter=10,
)[0]
xpt.assert_close(x_sb, x_true, atol=1e-2, xp=xp)

for sp_cls in (IRLS, SplitBregman):
    assert sp_cls.__xp_capabilities__["np_only"] is False
    assert sp_cls.__xp_capabilities__["jax_jit"] is False
    assert sp_cls.__xp_capabilities__["allow_dask_compute"] is False

# OMP and SPGL1
from pylops.optimization.cls_sparsity import OMP, SPGL1

assert OMP.__xp_capabilities__["np_only"] is False
assert OMP.__xp_capabilities__["jax_jit"] is False
assert OMP.__xp_capabilities__["allow_dask_compute"] is False
assert [b for b, _ in OMP.__xp_capabilities__["skip_backends"]] == ["array_api_strict"]
assert SPGL1.__xp_capabilities__["np_only"] is True

# FFT, FFT2D, FFTND
from pylops.signalprocessing import FFT, FFT2D, FFTND

x_fft = xp.asarray(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
F1 = FFT(dims=4, dtype="float64")
y_f1 = F1 @ x_fft
xpt.assert_close(F1.H @ y_f1, x_fft, atol=1e-12, xp=xp)

F1r = FFT(dims=4, real=True, dtype="float64")
y_f1r = F1r @ x_fft
xpt.assert_close(F1r.H @ y_f1r, x_fft, atol=1e-12, xp=xp)

x_fft2 = xp.asarray(np.arange(1, 13, dtype=np.float64).reshape(3, 4))
F2 = FFT2D(dims=(3, 4), dtype="float64")
y_f2 = F2 @ xp.reshape(x_fft2, (-1,))
xpt.assert_close(F2.H @ y_f2, xp.reshape(x_fft2, (-1,)), atol=1e-12, xp=xp)

F2r = FFT2D(dims=(3, 4), real=True, dtype="float64")
y_f2r = F2r @ xp.reshape(x_fft2, (-1,))
xpt.assert_close(F2r.H @ y_f2r, xp.reshape(x_fft2, (-1,)), atol=1e-12, xp=xp)

x_fft3 = xp.asarray(np.arange(1, 25, dtype=np.float64).reshape(2, 3, 4))
F3 = FFTND(dims=(2, 3, 4), engine="numpy", dtype="float64")
y_f3 = F3 @ xp.reshape(x_fft3, (-1,))
xpt.assert_close(F3.H @ y_f3, xp.reshape(x_fft3, (-1,)), atol=1e-12, xp=xp)

F3r = FFTND(dims=(2, 3, 4), engine="numpy", real=True, dtype="float64")
y_f3r = F3r @ xp.reshape(x_fft3, (-1,))
xpt.assert_close(F3r.H @ y_f3r, xp.reshape(x_fft3, (-1,)), atol=1e-12, xp=xp)

for fft_fn in (FFT, FFT2D, FFTND):
    assert fft_fn.__xp_capabilities__["np_only"] is False

# SciPy FFT engine with SCIPY_ARRAY_API=1
for real in (False, True):
    F1s = FFT(dims=4, engine="scipy", real=real, dtype="float64")
    xpt.assert_close(F1s.H @ (F1s @ x_fft), x_fft, atol=1e-12, xp=xp)
    F2s = FFT2D(dims=(3, 4), engine="scipy", real=real, dtype="float64")
    xpt.assert_close(
        F2s.H @ (F2s @ xp.reshape(x_fft2, (-1,))),
        xp.reshape(x_fft2, (-1,)),
        atol=1e-12,
        xp=xp,
    )
    F3s = FFTND(dims=(2, 3, 4), engine="scipy", real=real, dtype="float64")
    xpt.assert_close(
        F3s.H @ (F3s @ xp.reshape(x_fft3, (-1,))),
        xp.reshape(x_fft3, (-1,)),
        atol=1e-12,
        xp=xp,
    )

# Fredholm1, Shift, Bilinear, Interp
from pylops.signalprocessing import Bilinear, Fredholm1, Interp, Shift

G_np = np.arange(1, 2 * 3 * 4 + 1, dtype=np.float64).reshape(2, 3, 4)
G_xp = xp.asarray(G_np)
x_fr = xp.asarray(np.arange(1, 2 * 4 * 2 + 1, dtype=np.float64))
for saveGt in (True, False):
    Frop = Fredholm1(G_xp, nz=2, saveGt=saveGt, usematmul=True, dtype="float64")
    y_fr = Frop @ x_fr
    xpt.assert_close(
        y_fr,
        xp.asarray(Fredholm1(G_np, nz=2, saveGt=saveGt, usematmul=True) @ np.arange(1, 2 * 4 * 2 + 1, dtype=np.float64)),
        xp=xp,
    )
    xpt.assert_close(
        Frop.H @ y_fr,
        xp.asarray(Fredholm1(G_np, nz=2, saveGt=saveGt, usematmul=True).H @ (Fredholm1(G_np, nz=2, saveGt=saveGt, usematmul=True) @ np.arange(1, 2 * 4 * 2 + 1, dtype=np.float64))),
        xp=xp,
    )

assert Fredholm1.__xp_capabilities__["np_only"] is False
assert [b for b, _ in Shift.__xp_capabilities__["skip_backends"]] == [
    "array_api_strict",
    "torch",
]
assert [b for b, _ in Bilinear.__xp_capabilities__["skip_backends"]] == ["array_api_strict"]
assert [b for b, _ in Interp.__xp_capabilities__["skip_backends"]] == ["array_api_strict"]

# Sliding1D/2D/3D and Patch2D/3D
from pylops.signalprocessing import Patch2D, Patch3D, Sliding1D, Sliding2D, Sliding3D

for win_cls in (Sliding1D, Sliding2D, Sliding3D, Patch2D, Patch3D):
    assert [b for b, _ in win_cls.__xp_capabilities__["skip_backends"]] == [
        "array_api_strict"
    ]

# DCT, DWT, DWT2D, DWTND, DTCWT
from pylops.signalprocessing import DCT, DTCWT, DWT, DWT2D, DWTND

DctOp = DCT(dims=(3, 4), type=2, dtype="float64")
x_dct = xp.reshape(x_fft2, (-1,))
xpt.assert_close(DctOp.H @ (DctOp @ x_dct), x_dct, atol=1e-12, xp=xp)
assert DCT.__xp_capabilities__["np_only"] is False
for wt_cls in (DWT, DWT2D, DWTND, DTCWT):
    assert wt_cls.__xp_capabilities__["np_only"] is True

# Capability metadata checks
for op_cls in (Zero, Identity, MatrixMult, FirstDerivative, SecondDerivative):
    assert op_cls.__xp_capabilities__["np_only"] is False
assert Restriction.mask.__xp_capabilities__["np_only"] is True
assert D.__xp_capabilities__["np_only"] is False
assert D.__xp_capabilities__["cpu_only"] is False
assert D.div.__xp_capabilities__["np_only"] is True
assert D.eigs.__xp_capabilities__["np_only"] is True
assert D.cond.__xp_capabilities__["np_only"] is True
for solver_cls in (CG, CGLS, LSQR):
    assert solver_cls.__xp_capabilities__["np_only"] is False
    assert solver_cls.__xp_capabilities__["jax_jit"] is False
    assert solver_cls.__xp_capabilities__["allow_dask_compute"] is False

# inplace_* helpers via array_api_extra.at
from pylops.utils.backend import (
    inplace_add,
    inplace_divide,
    inplace_multiply,
    inplace_set,
)

y_ip = xp.zeros((3, 4), dtype=xp.float64)
sl = (slice(0, 2), slice(None))
y_ip = inplace_set(xp.ones((2, 4), dtype=xp.float64), y_ip, sl)
y_ip = inplace_add(xp.ones((2, 4), dtype=xp.float64), y_ip, sl)
y_ip = inplace_multiply(3.0, y_ip, sl)
y_ip = inplace_divide(2.0, y_ip, sl)
expected_ip = xp.asarray(
    [[3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0], [0.0, 0.0, 0.0, 0.0]],
    dtype=xp.float64,
)
xpt.assert_close(y_ip, expected_ip, xp=xp)

# LinearOperator algebra (_Scaled, _Sum, _Power, _Transposed, _Conj)
from pylops.basicoperators import Diagonal

D_alg = Diagonal(xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64), dtype="float64")
S_alg = (2.0 + 3.0j) * D_alg
X_alg = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=xp.float64)
xpt.assert_close(
    S_alg.H.matmat(X_alg),
    (2.0 - 3.0j) * D_alg.matmat(X_alg),
    xp=xp,
)
Sum_alg = D_alg + D_alg
Pow_alg = D_alg**2
x_alg = xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64)
xpt.assert_close(Sum_alg @ x_alg, 2.0 * (D_alg @ x_alg), xp=xp)
xpt.assert_close(Pow_alg @ x_alg, D_alg @ (D_alg @ x_alg), xp=xp)
xpt.assert_close(D_alg.T @ x_alg, D_alg @ x_alg, xp=xp)
xpt.assert_close(S_alg.conj() @ x_alg, (2.0 - 3.0j) * (D_alg @ x_alg), xp=xp)

# Complex sub-operator + real input in BlockDiag / HStack / VStack
Dc_mix = Diagonal(xp.asarray([1.0 + 2.0j, 3.0 - 1.0j], dtype=xp.complex128), dtype="complex128")
Dr_mix = Diagonal(xp.asarray([2.0, 4.0], dtype=xp.float64), dtype="float64")
x4_mix = xp.asarray([1.0, 1.0, 1.0, 1.0], dtype=xp.float64)
x2_mix = xp.asarray([1.0, 1.0], dtype=xp.float64)
assert xp.isdtype((BlockDiag([Dc_mix, Dr_mix]) @ x4_mix).dtype, "complex floating")
assert xp.isdtype((HStack([Dc_mix, Dr_mix]) @ x4_mix).dtype, "complex floating")
assert xp.isdtype((VStack([Dc_mix, Dr_mix]) @ x2_mix).dtype, "complex floating")

# Imag on real input
xpt.assert_close(Imag(3) @ x_alg, xp.zeros(3, dtype=xp.float64), xp=xp)

# float32 preservation in LSQR and preconditioned CG
A32 = Diagonal(xp.asarray([2.0, 3.0, 4.0], dtype=xp.float32), dtype="float32")
b32 = xp.asarray([2.0, 6.0, 12.0], dtype=xp.float32)
x_lsqr32 = LSQR(A32).solve(b32, niter=5)[0]
assert x_lsqr32.dtype == xp.float32
xpt.assert_close(x_lsqr32, xp.asarray([1.0, 2.0, 3.0], dtype=xp.float32), rtol=1e-4, xp=xp)

M_prec = Diagonal(xp.asarray([0.5, 1.0 / 3.0, 0.25], dtype=xp.float64), dtype="float64")
A_prec = Diagonal(xp.asarray([2.0, 3.0, 4.0], dtype=xp.float64), dtype="float64")
b_prec = xp.asarray([2.0, 6.0, 12.0], dtype=xp.float64)
x_cg_prec = CG(A_prec).solve(b_prec, M=M_prec, niter=5)[0]
xpt.assert_close(x_cg_prec, xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64), atol=1e-12, xp=xp)

# Fredholm1 usematmul=False (nz=1 and nz=2)
G_cpx = xp.asarray(np.ones((2, 3, 4), dtype=np.complex128))
for nz_fr, x_shape in ((1, (2, 4, 1)), (2, (2, 4, 2))):
    Fop_l = Fredholm1(G_cpx, nz=nz_fr, saveGt=False, usematmul=False)
    x_fl = xp.asarray(np.ones(x_shape, dtype=np.float64))
    y_fl = Fop_l @ x_fl
    assert xp.isdtype(y_fl.dtype, "complex floating")
    assert (Fop_l.H @ y_fl).shape == x_shape

# FFT / FFTND _rmatvec on real inputs when real=False
F1_c = FFT(dims=(8,), real=False)
assert (F1_c.H @ xp.ones(8, dtype=xp.float64)).shape == (8,)
Fn_c = FFTND(dims=(4, 4), axes=(-2, -1), real=False)
assert (Fn_c.H @ xp.ones((4, 4), dtype=xp.float64)).shape == (4, 4)

# Non-default device preservation
dev1 = xp.Device("device1")
x_dev = xp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=xp.float64, device=dev1)
for dev_op in (
    FirstDerivative(6),
    SecondDerivative(6),
    Symmetrize(6),
    Zero(4, 6),
    CausalIntegration(6, kind="trapezoidal", removefirst=True),
    FFT((6,), nfft=12),
):
    y_dev = dev_op @ x_dev
    assert y_dev.device == dev1
    assert (dev_op.H @ y_dev).device == dev1

D_dev = Diagonal(xp.asarray([2.0, 3.0, 4.0], dtype=xp.float64, device=dev1))
b_dev = xp.asarray([2.0, 6.0, 12.0], dtype=xp.float64, device=dev1)
assert CG(D_dev).solve(b_dev, niter=5)[0].device == dev1
assert LSQR(D_dev).solve(b_dev, niter=5)[0].device == dev1
assert ISTA(D_dev).solve(b_dev, niter=5, eps=0.01, alpha=0.05)[0].device == dev1

# inplace_add accumulate=True on NumPy under PYLOPS_ARRAY_API=1
y_acc = np.zeros(3)
res_acc = inplace_add(np.array([1.0, 2.0, 3.0]), y_acc, np.array([0, 0, 1]), accumulate=True)
assert np.allclose(res_acc, [3.0, 3.0, 0.0])

print("OK")
"""


def test_array_api_strict_suite():
    """Verify Array API operators, solvers, algebra, and devices with array_api_strict."""
    pytest.importorskip("array_api_compat")
    pytest.importorskip("array_api_strict")

    env = os.environ.copy()
    env["PYLOPS_ARRAY_API"] = "1"
    env["SCIPY_ARRAY_API"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _STRICT_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_array_api_disabled_by_default():
    """Verify PYLOPS_ARRAY_API is disabled when environment variable is unset."""
    env = os.environ.copy()
    env.pop("PYLOPS_ARRAY_API", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pylops.utils import deps; assert deps.array_api_enabled is False; print('OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK" in proc.stdout


@pytest.mark.parametrize(
    "subpackage",
    [
        "basicoperators",
        "signalprocessing",
        "avo",
        "waveeqprocessing",
        "medical",
        "torchoperator",
    ],
)
def test_xp_capabilities_coverage_and_schema(subpackage):
    """Verify all public exports in each subpackage declare valid __xp_capabilities__."""
    mod = __import__(f"pylops.{subpackage}", fromlist=["*"])
    for name in mod.__all__:
        obj = getattr(mod, name)
        assert hasattr(obj, "__xp_capabilities__"), (
            f"pylops.{subpackage}.{name} is missing __xp_capabilities__"
        )
        caps = obj.__xp_capabilities__
        for key in ("np_only", "cpu_only", "jax_jit", "allow_dask_compute"):
            assert isinstance(caps[key], bool), (
                f"{subpackage}.{name}.__xp_capabilities__[{key!r}] must be bool"
            )
        assert isinstance(caps["skip_backends"], tuple)
        for entry in caps["skip_backends"]:
            assert isinstance(entry, tuple) and len(entry) == 2
            assert isinstance(entry[0], str) and isinstance(entry[1], str)


def test_xp_capabilities_solvers_schema():
    """Verify solver classes declare valid __xp_capabilities__ metadata."""
    from pylops.optimization.cls_basic import CG, CGLS, LSQR
    from pylops.optimization.cls_leastsquares import (
        NormalEquationsInversion,
        PreconditionedInversion,
        RegularizedInversion,
    )
    from pylops.optimization.cls_sparsity import (
        FISTA,
        IRLS,
        ISTA,
        OMP,
        SPGL1,
        SplitBregman,
    )

    for solver in (
        CG,
        CGLS,
        LSQR,
        NormalEquationsInversion,
        RegularizedInversion,
        PreconditionedInversion,
        IRLS,
        OMP,
        ISTA,
        FISTA,
        SPGL1,
        SplitBregman,
    ):
        caps = solver.__xp_capabilities__
        for key in ("np_only", "cpu_only", "jax_jit", "allow_dask_compute"):
            assert isinstance(caps[key], bool)
        assert isinstance(caps["skip_backends"], tuple)
        for entry in caps["skip_backends"]:
            assert isinstance(entry, tuple) and len(entry) == 2
            assert isinstance(entry[0], str) and isinstance(entry[1], str)
