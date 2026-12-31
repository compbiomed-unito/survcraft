r"""Validation of time grids and event indicators shared by builders and estimators."""

from __future__ import annotations

import numpy
from numpy.typing import ArrayLike


def _validate_time_grid(values: ArrayLike, *, name: str) -> numpy.ndarray:
    r"""Validate a zero-based increasing grid in model float32 precision.

    Parameters
    ----------
    values : array-like
        One-dimensional numeric time grid with at least two points.
    name : str
        Argument name used in diagnostics.

    Returns
    -------
    numpy.ndarray of float32
        Finite nonnegative grid starting at zero and strictly increasing.

    Raises
    ------
    ValueError
        If the grid violates these conditions, including after conversion.
    """

    try:
        grid = numpy.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional numeric grid") from exc
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"{name} must be one-dimensional with at least two points")
    if (
        grid.dtype.kind not in "iuf"
        or not numpy.isfinite(grid).all()
        or (grid < 0).any()
    ):
        raise ValueError(f"{name} must contain finite nonnegative numeric values")
    if grid[0] != 0:
        raise ValueError(f"{name} must start at zero")
    if not (grid[1:] > grid[:-1]).all():
        raise ValueError(f"{name} must be strictly increasing")
    with numpy.errstate(over="ignore", under="ignore", invalid="ignore"):
        grid = grid.astype(numpy.float32)
    if not numpy.isfinite(grid).all():
        raise ValueError(f"{name} must remain finite after float32 conversion")
    if not (grid[1:] > grid[:-1]).all():
        raise ValueError(f"{name} must remain strictly increasing after float32 conversion")
    return grid


def _is_valid_event(event: numpy.ndarray) -> bool:
    r"""Check that events are boolean indicators or nonnegative integer cause codes.

    Parameters
    ----------
    event : numpy.ndarray
        Event vector to check.

    Returns
    -------
    bool
        True for a boolean array (True = event, False = censored), or for an
        integer array with values >= 0 (0 = censored, k >= 1 = event of cause k).
    """
    return event.dtype == numpy.bool_ or (
        event.dtype.kind in "iu" and bool((event >= 0).all())
    )
