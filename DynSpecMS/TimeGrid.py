"""
The regular time grid that RIMS fills with the dumps of its measurement sets.

One grid serves all the MSs of a run. It starts at the earliest dump of any of them,
ends at the latest, and is spaced by the integration time (INTERVAL), so each dump of an
MS whose dumps are on the grid has a cell to itself. MSs observed at different times
share the grid: each dump goes to the cell nearest it.
"""
import numpy as np


def regular_time_grid(tmin, tmax, dt):
    """Cell times of a grid spaced dt that has cells at both tmin and tmax.

    tmin and tmax are dump times, the midpoints of the first and last integrations, so
    the grid spans (tmax - tmin) / dt steps and holds one cell more than that. The step
    count is rounded because INTERVAL is not exactly the spacing of the dump times:
    rounding it up instead loses the cell of the last dump whenever INTERVAL is slightly
    longer than the spacing, and the last two dumps then land in one cell.

    Args:
        tmin: The earliest dump time (s).
        tmax: The latest dump time (s).
        dt: The grid spacing (s), the integration time.

    Returns:
        numpy.ndarray: The cell times (s), from tmin.
    """
    ncells = int(np.rint((tmax - tmin) / dt)) + 1
    return tmin + np.arange(ncells) * dt


def nearest_cells(grid, times):
    """Index of the grid cell nearest each time, the earlier one of two equally near.

    This is numpy.argmin(numpy.abs(grid - time)) for each time, computed in one pass.

    Args:
        grid: The cell times (s), increasing.
        times: The dump times (s), a scalar or an array.

    Returns:
        numpy.ndarray: The cell indices, shaped as times.
    """
    times = np.asarray(times, dtype=float)
    if grid.size == 1:
        return np.zeros(times.shape, dtype=np.int64)
    later = np.clip(np.searchsorted(grid, times), 1, grid.size - 1)
    earlier = later - 1
    return np.where(np.abs(times - grid[earlier]) <= np.abs(grid[later] - times), earlier, later)


def count_dumps_sharing_cells(grid, times):
    """Number of the dumps that land in a cell another of them has already taken.

    Args:
        grid: The cell times (s), increasing.
        times: The dump times (s) of one MS.

    Returns:
        int: The dumps beyond the first in each cell; 0 if each dump has a cell to itself.
    """
    cells = nearest_cells(grid, times)
    return int(cells.size - np.unique(cells).size)
