import os
import subprocess
import sys

import pytest

_STRICT_SCRIPT = """
import numpy as np
import array_api_strict as xp
import pylops
from pylops.utils import deps
from pylops.utils.backend import (
    array_is_complex,
    array_namespace,
    array_ravel,
    array_reshape,
    array_swapaxes,
)

assert deps.array_api_enabled is True

# 1D real Diagonal
d = xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.float64)
x = xp.asarray([10.0, 20.0, 30.0, 40.0], dtype=xp.float64)
D = pylops.Diagonal(d, dtype=np.float64)

assert array_namespace(d) is xp
assert array_is_complex(d) is False

y = D @ x
assert type(y) is type(x)
np.testing.assert_allclose(np.asarray(y), [10.0, 40.0, 90.0, 160.0])

x_adj = D.H @ y
assert type(x_adj) is type(x)
np.testing.assert_allclose(np.asarray(x_adj), [10.0, 80.0, 270.0, 640.0])

# matmat
X = xp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=xp.float64)
Y = D @ X
assert type(Y) is type(X)
np.testing.assert_allclose(np.asarray(Y), np.asarray(d)[:, None] * np.asarray(X))

# matrix() and todense()
M = D.matrix()
assert type(M) is type(d)
np.testing.assert_allclose(np.asarray(M), np.diag([1.0, 2.0, 3.0, 4.0]))

M_dense = D.todense()
assert type(M_dense) is type(d)
np.testing.assert_allclose(np.asarray(M_dense), np.diag([1.0, 2.0, 3.0, 4.0]))

# 1D complex Diagonal
dc = xp.asarray([1.0 + 2.0j, 3.0 - 4.0j], dtype=xp.complex128)
xc = xp.asarray([2.0 - 1.0j, 1.0 + 1.0j], dtype=xp.complex128)
Dc = pylops.Diagonal(dc, dtype=np.complex128)
assert array_is_complex(dc) is True
yc = Dc @ xc
assert type(yc) is type(xc)
np.testing.assert_allclose(np.asarray(yc), np.asarray(dc) * np.asarray(xc))
xac = Dc.H @ xc
assert type(xac) is type(xc)
np.testing.assert_allclose(np.asarray(xac), np.conj(np.asarray(dc)) * np.asarray(xc))

# ND broadcasting Diagonal
d2 = xp.asarray([1.0, 2.0, 3.0], dtype=xp.float64)
x2 = xp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=xp.float64)
D2 = pylops.Diagonal(d2, dims=(2, 3), axis=1, dtype=np.float64)
y2 = D2 @ x2
assert type(y2) is type(x2)
np.testing.assert_allclose(np.asarray(y2), np.asarray(x2) * np.asarray(d2)[None, :])

# Backend helpers
assert array_reshape(x2, (3, 2)).shape == (3, 2)
assert array_ravel(x2).shape == (6,)
assert array_swapaxes(x2, 0, 1).shape == (3, 2)

# Mixing mismatched array namespaces must raise TypeError (no silent transfer)
try:
    _ = D @ np.array([1.0, 2.0, 3.0, 4.0])
except TypeError:
    pass
else:
    raise AssertionError("Expected TypeError when mixing array_api_strict and numpy")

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
