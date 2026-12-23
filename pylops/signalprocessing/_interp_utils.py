import warnings

import numpy as np

from pylops.utils.typing import NDArray


def _ensure_iava_is_unique(
    iava: NDArray,
    axis: int | None = None,
) -> None:
    """
    Ensures that all elements of ``iava`` are unique.
    """

    _, count = np.unique(
        iava,
        axis=axis,
        return_counts=True,
    )

    if np.any(count > 1):
        msg = "Found repeated/non-unique values in iava."
        raise ValueError(msg)

    return


def _clip_iava_above_last_sample_index(
    iava: NDArray,
    sample_size: int,
) -> NDArray:
    """
    Ensures that elements in ``iava`` do not exceed the last sample index.
    Elements above the penultimate sample are clipped to the next closest float value
    below the last sample index. When this happens, a warning is issued.
    """

    last_sample_index = sample_size - 1
    outside = iava >= last_sample_index
    if np.any(outside):
        warnings.warn(
            "At least one value in iava is beyond the penultimate sample index "
            f"{last_sample_index}. Out-of-bound-values are forced below penultimate "
            "sample.",
            stacklevel=2,
        )

        # Keep the copy at least as precise as nextafter's result. Storing it
        # in float16 or float32 would round it back up to the last index.
        iava = iava.astype(np.result_type(iava.dtype, np.float64), copy=True)
        iava[np.where(outside)] = np.nextafter(last_sample_index, -np.inf)

    _ensure_iava_is_unique(iava=iava)

    return iava
