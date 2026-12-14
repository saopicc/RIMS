"""
Tests of DynSpecMS.ZarrBeam: a zarr beam dataset named in [Beam] FITSFile must give
DDFacet's ClassFITSBeam the beam a FITS pattern holding the same cubes gives, and take
part in its choice among beam sets of different frequency coverage.

Run with: python -m pytest tests
"""
import types

import numpy as np
import pytest
import xarray as xr
from astropy.io import fits

from DynSpecMS import ZarrBeam
from DDFacet.Data import ClassFITSBeam

# A small linear-feed array at the MeerKAT site, pointed at the FK Aqr field
STATION_POSITIONS = np.array([[5109224.0, 2006790.3, -3239100.7],
                              [5109247.7, 2006736.8, -3239096.1],
                              [5109222.6, 2006688.9, -3239165.6]])
POINTING = np.deg2rad([339.08, -22.41])
MS_FREQS = np.linspace(610e6, 690e6, 8)
TIMES = 5173693874.0 + np.array([0., 1800., 3600.])          # MJD seconds
# [Beam] options as in the UHF parset, apart from FITSFile
BEAM_OPTS = dict(Model="FITS", NBand=4, CenterNorm=True, FITSFeed="xy", FITSFeedSwap=True,
                 DtBeamMin=5, FITSParAngleIncDeg=0.0, FITSLAxis="-X", FITSMAxis="Y",
                 FITSVerbosity=0, FITSFrame="altaz", FeedAngle=0.0, ApplyPJones=1,
                 FlipVisibilityHands=1, ForceScalar=False)
CORRS = ["xx", "xy", "yx", "yy"]


@pytest.fixture(autouse=True)
def empty_beam_cache():
    """ClassFITSBeam caches voltage beams in a class attribute, across instances."""
    ClassFITSBeam.ClassFITSBeam._vb_cache.clear()
    yield
    ClassFITSBeam.ClassFITSBeam._vb_cache.clear()


def _ms():
    return types.SimpleNamespace(StationNames=["m000", "m001", "m002"], StationPos=STATION_POSITIONS,
                                 PointingRadec=POINTING, ChanFreq=MS_FREQS,
                                 ChanWidth=np.full(MS_FREQS.size, MS_FREQS[1] - MS_FREQS[0]),
                                 na=STATION_POSITIONS.shape[0], CorrelationNames=["XX", "XY", "YX", "YY"])


def _jones(freqs, npix=25, step=0.25, seed=1):
    """An asymmetric, frequency-dependent complex beam, (2, 2, FREQ, Y, X), with its X/Y axis in degrees."""
    rng = np.random.default_rng(seed)
    axis = (np.arange(npix) - npix // 2) * step
    x, y = np.meshgrid(axis, axis)
    jones = np.empty((2, 2, freqs.size, npix, npix), np.complex64)
    for i in range(2):
        for j in range(2):
            for k, f in enumerate(freqs):
                width = 1.2 * 700e6 / f * (1.1 if i else 0.9)
                amplitude = 1. if i == j else 0.03 * rng.uniform(0.5, 1.)
                jones[i, j, k] = (amplitude * np.exp(-((x - 0.1 * i) ** 2 + 1.3 * (y + 0.05 * j) ** 2) / width ** 2)
                                  * np.exp(1j * (0.2 * x + 0.1 * y * (i - j) + rng.uniform(-0.1, 0.1))))
    return axis, jones


def _write_store(path, axis, freqs, jones):
    xr.Dataset(dict(jones=xr.DataArray(jones, dims=ZarrBeam.JONES_DIMS,
                                       coords=dict(receptor_i=[0, 1], receptor_j=[0, 1], FREQ=freqs, Y=axis, X=axis))
                    )).to_zarr(str(path), mode="w")
    return str(path)


def _write_fits(directory, axis, freqs, jones):
    """The same cubes as FITS, one file per Jones element and part; returns their pattern."""
    header = fits.Header()
    for number, (ctype, values, unit) in enumerate([("X", axis, "deg"), ("Y", axis, "deg"), ("FREQ", freqs, "Hz")], 1):
        header.update({f"CTYPE{number}": ctype, f"CRPIX{number}": 1, f"CRVAL{number}": values[0],
                       f"CDELT{number}": values[1] - values[0], f"CUNIT{number}": unit})
    for (i, j), corr in zip([(0, 0), (0, 1), (1, 0), (1, 1)], CORRS):
        for part, data in (("re", jones[i, j].real), ("im", jones[i, j].imag)):
            fits.PrimaryHDU(data.astype(np.float32), header).writeto(directory / f"beam_{corr}_{part}.fits")
    return str(directory / "beam_$(xy)_$(reim).fits")


def _beam_machine(fitsfile):
    opts = ZarrBeam.register_zarr_beamsets(dict(BEAM_OPTS, FITSFile=fitsfile))
    return ClassFITSBeam.ClassFITSBeam(_ms(), opts)


def _evaluate(machine):
    """Beam at the pointing centre and two other directions, at each test time."""
    ra = POINTING[0] + np.deg2rad([0., 0.6, -1.4])
    dec = POINTING[1] + np.deg2rad([0., 1.2, 0.5])
    return np.array([machine.evaluateBeam(t, ra, dec) for t in TIMES])


def test_zarr_store_gives_the_beam_of_the_fits_pattern(tmp_path):
    freqs = np.linspace(600e6, 700e6, 5)
    axis, jones = _jones(freqs)
    pattern = _write_fits(tmp_path, axis, freqs, jones)
    store = _write_store(tmp_path / "beam.bds.zarr", axis, freqs, jones)
    from_fits = _evaluate(_beam_machine(pattern))
    ClassFITSBeam.ClassFITSBeam._vb_cache.clear()
    from_zarr = _evaluate(_beam_machine(store))
    assert np.abs(from_fits).max() > 0.1
    np.testing.assert_array_equal(from_zarr, from_fits)


def test_store_is_chosen_by_frequency_coverage_among_patterns_and_stores(tmp_path):
    near, far = np.linspace(600e6, 700e6, 5), np.linspace(1300e6, 1400e6, 5)
    axis, jones_near = _jones(near, seed=2)
    _, jones_far = _jones(far, seed=3)
    (tmp_path / "far").mkdir()
    far_pattern = _write_fits(tmp_path / "far", axis, far, jones_far)
    far_store = _write_store(tmp_path / "far.bds.zarr", axis, far, jones_far)
    near_store = _write_store(tmp_path / "near.bds.zarr", axis, near, jones_near)
    for beamsets in ([far_pattern, near_store], [near_store, far_store], f"{far_store},{near_store}"):
        machine = _beam_machine(beamsets)
        vb, filenames = machine.vbs["m000"]["xx"]
        assert filenames[0].startswith(near_store + ":"), beamsets
        assert vb._freqgrid[0] == near[0]


def test_fits_only_options_are_returned_unchanged():
    opts = dict(BEAM_OPTS, FITSFile="beams/mkt_$(xy)_$(reim).fits")
    assert ZarrBeam.register_zarr_beamsets(opts) is opts


def test_missing_store_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ZarrBeam.register_zarr_beamsets(dict(BEAM_OPTS, FITSFile=str(tmp_path / "absent.bds.zarr")))


def test_store_without_jones_variable_raises(tmp_path):
    freqs = np.linspace(600e6, 700e6, 3)
    axis, jones = _jones(freqs)
    store = str(tmp_path / "stokes.bds.zarr")
    xr.Dataset(dict(stokes=xr.DataArray(np.abs(jones), dims=("stokes_i", "stokes_j", "FREQ", "Y", "X"),
                                        coords=dict(FREQ=freqs, Y=axis, X=axis)))).to_zarr(store, mode="w")
    with pytest.raises(ValueError, match="jones"):
        ZarrBeam.register_zarr_beamsets(dict(BEAM_OPTS, FITSFile=store))


def test_unevenly_spaced_axis_raises(tmp_path):
    freqs = np.array([600e6, 650e6, 690e6])
    axis, jones = _jones(freqs)
    store = _write_store(tmp_path / "uneven.bds.zarr", axis, freqs, jones)
    with pytest.raises(ValueError, match="FREQ is not uniformly spaced"):
        ZarrBeam.register_zarr_beamsets(dict(BEAM_OPTS, FITSFile=store))


def test_circular_feed_is_rejected(tmp_path):
    freqs = np.linspace(600e6, 700e6, 3)
    axis, jones = _jones(freqs)
    store = _write_store(tmp_path / "beam.bds.zarr", axis, freqs, jones)
    with pytest.raises(ValueError, match="linear"):
        ZarrBeam.register_zarr_beamsets(dict(BEAM_OPTS, FITSFile=store, FITSFeed="rl"))
