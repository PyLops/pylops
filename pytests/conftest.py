import os
import sys
from importlib.util import find_spec

import numpy as np
import pytest

SEED = 10


@pytest.fixture(autouse=True)
def seed_random_generators():
    """Seed the global random generators before every test.

    Seeds NumPy and, when the CuPy backend is active (``TEST_CUPY_PYLOPS=1``),
    CuPy as well, so that every test is deterministic and independent of the
    order in which tests are run.
    """
    np.random.seed(SEED)
    if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
        import cupy as cp

        cp.random.seed(SEED)


@pytest.fixture
def skip_fftw_with_mkl():
    # On Linux, pyFFTW may resolve FFTW planner symbols to oneMKL.
    mkl_available = sys.platform == "linux" and find_spec("mkl") is not None

    def skip(engine):
        if engine == "fftw" and mkl_available:
            pytest.skip("pyFFTW can conflict with oneMKL on Linux")

    return skip
