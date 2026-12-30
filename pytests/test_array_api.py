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

# Capability metadata checks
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

print("OK")
"""


def test_array_api_strict_diagonal():
    pytest.importorskip("array_api_compat")
    pytest.importorskip("array_api_strict")

    env = os.environ.copy()
    env["PYLOPS_ARRAY_API"] = "1"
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
