import os
import sys
from importlib.util import find_spec

import numpy as np
import pytest

# Importing pylops for the first time consumes numbers from NumPy's global
# random generator. Do it here, before any test module is collected, so that
# the seeding in ``pytest_collectstart`` below is not shifted depending on which
# test module happens to import pylops first.
import pylops  # noqa: F401

SEED = 10


def _seed_random_generators():
    """Seed NumPy and, when the CuPy backend is active (``TEST_CUPY_PYLOPS=1``),
    CuPy as well."""
    np.random.seed(SEED)
    if int(os.environ.get("TEST_CUPY_PYLOPS", 0)):
        import cupy as cp

        cp.random.seed(SEED)


def pytest_collectstart(collector):
    """Seed before each test module is imported.

    Some test modules draw random numbers at import time (e.g. random
    parametrizations or synthetic models defined at module level), which runs
    before any fixture. Reseeding here makes those draws reproducible and
    independent of which other modules are collected.
    """
    if isinstance(collector, pytest.Module):
        _seed_random_generators()


@pytest.fixture(autouse=True)
def seed_random_generators():
    """Seed the global random generators before every test, so that every test
    is deterministic and independent of the order in which tests are run."""
    _seed_random_generators()


@pytest.fixture
def skip_fftw_with_mkl():
    # On Linux, pyFFTW may resolve FFTW planner symbols to oneMKL.
    mkl_available = sys.platform == "linux" and find_spec("mkl") is not None

    def skip(engine):
        if engine == "fftw" and mkl_available:
            pytest.skip("pyFFTW can conflict with oneMKL on Linux")

    return skip
