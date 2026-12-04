import sys
from importlib.util import find_spec

import pytest


@pytest.fixture
def skip_fftw_with_mkl():
    # On Linux, pyFFTW may resolve FFTW planner symbols to oneMKL.
    mkl_available = sys.platform == "linux" and find_spec("mkl") is not None

    def skip(engine):
        if engine == "fftw" and mkl_available:
            pytest.skip("pyFFTW can conflict with oneMKL on Linux")

    return skip
