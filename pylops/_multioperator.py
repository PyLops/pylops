import threading
from collections.abc import Callable

import numpy as np

from pylops.utils.typing import ArrayProtocol, NDArray


def _matvec_rmatvec_map(op: Callable[[NDArray], ArrayProtocol], x: NDArray) -> NDArray:
    """matvec/rmatvec for multiprocessing / multithreading"""
    return np.asarray(op(x)).squeeze()


def _matvec_rmatvec_map_mt(
    op: Callable[[NDArray], ArrayProtocol],
    x: NDArray,
    y: NDArray,
    lock: threading.Lock,
) -> None:
    """rmatvec for multithreading with lock"""
    ylocal = np.asarray(op(x)).squeeze()
    with lock:
        y[:] += ylocal
