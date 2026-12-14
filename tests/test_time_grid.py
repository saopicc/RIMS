"""
Tests for the time grid RIMS fills with the dumps of its measurement sets.

The intervals are those of MeerKAT observation 1666977074: its INTERVAL (7.8951606 s)
is slightly longer than the spacing of its dump times (7.8951492 s).
"""
import numpy as np
import pytest

from DynSpecMS import TimeGrid

T0 = 5.17369e9
MEERKAT_INTERVAL = 7.8951606
MEERKAT_DUMP_SPACING = 7.8951492
NDUMP = 910


def _dumps(start, spacing, ndump=NDUMP):
    return start + np.arange(ndump) * spacing


def test_each_dump_has_a_cell_when_interval_is_longer_than_the_spacing():
    times = _dumps(T0, MEERKAT_DUMP_SPACING)
    grid = TimeGrid.regular_time_grid(times.min(), times.max(), MEERKAT_INTERVAL)

    assert grid.size == NDUMP
    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, times), np.arange(NDUMP))
    assert TimeGrid.count_dumps_sharing_cells(grid, times) == 0


def test_no_empty_cell_follows_the_last_dump_when_interval_is_shorter_than_the_spacing():
    times = _dumps(T0, MEERKAT_INTERVAL)
    grid = TimeGrid.regular_time_grid(times.min(), times.max(), MEERKAT_DUMP_SPACING)

    assert grid.size == NDUMP
    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, times), np.arange(NDUMP))


def test_a_single_dump_has_one_cell():
    grid = TimeGrid.regular_time_grid(T0, T0, MEERKAT_INTERVAL)

    np.testing.assert_array_equal(grid, [T0])
    assert int(TimeGrid.nearest_cells(grid, T0)) == 0


def test_measurement_sets_observed_at_different_times_share_the_grid():
    # The second MS starts 0.37 of a cell off the grid of the first, after a gap.
    first = _dumps(T0, MEERKAT_DUMP_SPACING, ndump=300)
    second = _dumps(T0 + 1000.37 * MEERKAT_INTERVAL, MEERKAT_DUMP_SPACING, ndump=300)
    tmin, tmax = min(first.min(), second.min()), max(first.max(), second.max())
    grid = TimeGrid.regular_time_grid(tmin, tmax, MEERKAT_INTERVAL)

    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, first), np.arange(300))
    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, second), 1000 + np.arange(300))
    assert TimeGrid.count_dumps_sharing_cells(grid, second) == 0
    assert abs(grid[-1] - second.max()) < MEERKAT_INTERVAL / 2


def test_cells_of_earlier_dumps_are_those_of_the_rounded_up_grid():
    # The grid that rounded its step count up assigned these dumps the same cells: only
    # a dump beyond its last cell moves, to a cell of its own.
    rng = np.random.default_rng(3)
    times = np.sort(T0 + rng.uniform(0, 500 * MEERKAT_INTERVAL, 400))
    grid = TimeGrid.regular_time_grid(times.min(), times.max(), MEERKAT_INTERVAL)
    rounded_up = times.min() + np.arange(int(np.ceil((times.max() - times.min()) / MEERKAT_INTERVAL))) * MEERKAT_INTERVAL
    inside = times < rounded_up[-1]

    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, times[inside]),
                                  [np.argmin(np.abs(rounded_up - t)) for t in times[inside]])


def test_nearest_cells_is_the_argmin_of_the_distance():
    grid = TimeGrid.regular_time_grid(T0, T0 + 20 * MEERKAT_INTERVAL, MEERKAT_INTERVAL)
    rng = np.random.default_rng(5)
    midpoints = (grid[:-1] + grid[1:]) / 2
    times = np.concatenate([rng.uniform(grid[0] - 30, grid[-1] + 30, 200), midpoints, grid])

    np.testing.assert_array_equal(TimeGrid.nearest_cells(grid, times),
                                  [np.argmin(np.abs(grid - t)) for t in times])


def test_dumps_finer_than_the_grid_are_counted_as_sharing_cells():
    # An MS with dumps twice as frequent as the INTERVAL the grid is spaced by
    times = _dumps(T0, MEERKAT_INTERVAL / 2, ndump=101)
    grid = TimeGrid.regular_time_grid(times.min(), times.max(), MEERKAT_INTERVAL)

    assert TimeGrid.count_dumps_sharing_cells(grid, times) == pytest.approx(50, abs=1)
