"""
Zarr beam datasets as DDFacet FITS-model beams.

DDFacet's FITS beam ([Beam] Model = FITS) reads its voltage patterns from one FITS cube per
Jones element and part, named by a pattern in [Beam] FITSFile such as
``mkt_$(xy)_$(reim).fits``. RIMS also takes, in the same setting, a beam dataset (BDS):
a zarr store such as the ``beam-<band>.bds.zarr`` that suricat
(``suricat.beams.mdv_beams_to_bds``) writes and breifast downloads, e.g.

    [Beam]
    Model = FITS
    FITSFile = primary_beam_data/beam-U.bds.zarr

A store is named by its path, which must end in ``.zarr``. Stores and FITS patterns may
be mixed in a comma-separated FITSFile list, and DDFacet then picks, as it does among
FITS patterns, the entry whose frequency coverage is closest to the MS.

The voltage pattern is the store's ``jones`` variable, with dimensions (receptor_i,
receptor_j, FREQ, Y, X), X and Y in degrees and FREQ in Hz. Element [i, j] stands for
the FITS pair of the linear correlation "xy"[i] + "xy"[j]: FITSFeedSwap, FITSLAxis and
FITSMAxis, the parallactic rotation, P-Jones and CenterNorm act on it as they act on
FITS beams, and it is interpolated by the same Cattery code.

DDFacet's ClassFITSBeam has no hook for other file formats, but it looks every voltage
pattern up in its cache, ClassFITSBeam._vb_cache, before it reads any file. Each store
is therefore loaded here, its elements are cached under the file names DDFacet derives
from a pattern standing for the store, and the store is replaced by that pattern in
FITSFile.
"""
import functools
import os

import numpy as np
import xarray as xr
from scipy.ndimage import spline_filter

# DDFacet's ClassFITSBeam uses pyrap.measures and pyrap.quanta at import, but does not import them
import pyrap.measures  # noqa: F401
import pyrap.quanta  # noqa: F401
from DDFacet.Data import ClassFITSBeam
from DDFacet.Other import logger

log = logger.getLogger("ZarrBeam")

ZARR_SUFFIX = ".zarr"
JONES_VARIABLE = "jones"
JONES_DIMS = ("receptor_i", "receptor_j", "FREQ", "Y", "X")
# FITS axis order of a beam cube (axis 1 is X), with the units of the BDS coordinates
FITS_AXES = ("X", "Y", "FREQ")
FITS_AXIS_UNITS = ("DEG", "DEG", "HZ")
# Receptors of a linear feed, in the order of the store's receptor_i and receptor_j
LINEAR_RECEPTORS = "xy"
# Appended to a store's path, this makes the pattern that stands for the store: DDFacet
# substitutes a correlation into $(xy) and re/im into $(reim)
STORE_PATTERN_SUFFIX = ":jones_$(xy)_$(reim)"
# The station type DDFacet substitutes when no station-type config is given. The store
# pattern has no $(stype), so this only completes the call to make_beam_filename
DEFAULT_STATION_TYPE = "cmd::default"


def is_zarr_beamset(beamset):
    """True if a FITSFile entry names a zarr store rather than a FITS pattern or config."""
    return beamset.strip().rstrip("/").endswith(ZARR_SUFFIX)


def _uniform_axis_header(store, axis, values):
    """FITS header cards for one axis, from its coordinate values, which must be uniformly spaced."""
    if values.size < 2:
        raise ValueError(f"zarr beam {store}: axis {axis} has {values.size} value(s), at least 2 are needed")
    step = values[1] - values[0]
    if not np.allclose(np.diff(values), step, rtol=1e-9, atol=0):
        raise ValueError(f"zarr beam {store}: axis {axis} is not uniformly spaced")
    return {"NAXIS": values.size, "CRPIX": 1, "CRVAL": float(values[0]), "CDELT": float(step)}


def _cube_header(store, ds):
    """The FITS header a beam cube on the store's grid would carry."""
    header = {"NAXIS": len(FITS_AXES)}
    for number, (axis, unit) in enumerate(zip(FITS_AXES, FITS_AXIS_UNITS), start=1):
        cards = _uniform_axis_header(store, axis, ds[axis].values)
        cards.update(CTYPE=axis, CUNIT=unit)
        header.update({f"{key}{number}": value for key, value in cards.items()})
    return header


class ZarrVoltageBeam(ClassFITSBeam.InterpolatedBeams.LMVoltageBeam):
    """A Cattery LMVoltageBeam whose pattern is one Jones element of a zarr beam dataset."""

    def read_element(self, store, jones, header):
        """Sets up the interpolator for one element, as LMVoltageBeam.read does for a FITS pair.

        Args:
            store: path of the store, for messages.
            jones: the element, a DataArray with dimensions FREQ, Y and X.
            header: the FITS header a cube on the store's grid would carry (_cube_header).
        """
        InterpolatedBeams = ClassFITSBeam.InterpolatedBeams
        # LMVoltageBeam.read holds the cube in FITS axis order (the numpy order reversed)
        beam = jones.transpose(*FITS_AXES).values.astype(complex)
        self._axes = axes = InterpolatedBeams.FITSAxes(header)
        laxis = axes.iaxis(self._l_axis)
        maxis = axes.iaxis(self._m_axis)
        if laxis < 0 or maxis < 0:
            raise ValueError(f"zarr beam {store}: FITSLAxis/FITSMAxis name axis {self._l_axis} or "
                             f"{self._m_axis}, but its axes are {', '.join(FITS_AXES[:2])}")
        self._lToPixel = functools.partial(axes.toPixel, laxis, sign=self._l_axis_sign)
        self._mToPixel = functools.partial(axes.toPixel, maxis, sign=self._m_axis_sign)
        freqaxis = axes.iaxis("FREQ")
        self._freqgrid = axes.grid(freqaxis)
        self._freqToPixel = functools.partial(axes.toPixel, freqaxis)
        for axis in laxis, maxis:
            axes.setUnitScale(axis, InterpolatedBeams.DEG)
        beam = beam.transpose([laxis, maxis, freqaxis])
        self._beam = beam
        if self._spline_order > 1:
            self._beam_real = spline_filter(beam.real, order=self._spline_order)
            self._beam_imag = spline_filter(beam.imag, order=self._spline_order)
        else:
            self._beam_real = beam.real
            self._beam_imag = beam.imag
        # DDFacet interpolates the real and imaginary parts, never the amplitude
        self._beam_ampl = None


def _cache_store(store, beam_opts, pattern):
    """Loads the four Jones elements of a store into ClassFITSBeam's cache, under the
    file names DDFacet derives from pattern. Elements cached already are kept."""
    cache = ClassFITSBeam.ClassFITSBeam._vb_cache
    ds = None
    for i, p in enumerate(LINEAR_RECEPTORS):
        for j, q in enumerate(LINEAR_RECEPTORS):
            filenames = tuple(ClassFITSBeam.make_beam_filename(pattern, p + q, reim, DEFAULT_STATION_TYPE)
                              for reim in ("re", "im"))
            if filenames in cache:
                continue
            if ds is None:
                if not os.path.isdir(store):
                    raise FileNotFoundError(f"[Beam] FITSFile names zarr beam {store}, which does not exist")
                ds = xr.open_zarr(store)
                if JONES_VARIABLE not in ds or tuple(ds[JONES_VARIABLE].dims) != JONES_DIMS:
                    raise ValueError(f"zarr beam {store}: a '{JONES_VARIABLE}' variable with dimensions "
                                     f"{JONES_DIMS} is needed")
                header = _cube_header(store, ds)
                print(f"loading zarr beam {store}: {ds.sizes['FREQ']} channels, "
                      f"{header['CRVAL3']*1e-6:.1f} to "
                      f"{(header['CRVAL3'] + (ds.sizes['FREQ'] - 1)*header['CDELT3'])*1e-6:.1f} MHz", file=log)
            vb = ZarrVoltageBeam(verbose=beam_opts["FITSVerbosity"],
                                 l_axis=beam_opts["FITSLAxis"],
                                 m_axis=beam_opts["FITSMAxis"])
            vb.read_element(store, ds[JONES_VARIABLE].isel(receptor_i=i, receptor_j=j), header)
            cache[filenames] = vb
            print(f"  {JONES_VARIABLE}[{i},{j}] stands for the {p + q} pattern pair", file=log)


def register_zarr_beamsets(beam_opts):
    """Makes the zarr stores named in [Beam] FITSFile available to DDFacet's ClassFITSBeam.

    Args:
        beam_opts: the [Beam] options, as read from the parset.

    Returns:
        The options, with each zarr store in FITSFile replaced by the pattern its Jones
        elements are cached under. Without stores, beam_opts itself.

    Raises:
        ValueError: if FITSFeed names a circular feed, or a store has no usable 'jones' variable.
        FileNotFoundError: if a store does not exist.
    """
    beamsets = beam_opts.get("FITSFile") or []
    if not isinstance(beamsets, list):
        beamsets = beamsets.split(",")
    if not any(is_zarr_beamset(beamset) for beamset in beamsets):
        return beam_opts
    feed = (beam_opts.get("FITSFeed") or "").lower()
    if feed and feed != LINEAR_RECEPTORS:
        raise ValueError(f"[Beam] FITSFeed is '{feed}', but zarr beams hold linear (xy) Jones matrices")
    patterns = []
    for beamset in beamsets:
        if is_zarr_beamset(beamset):
            store = beamset.strip().rstrip("/")
            pattern = store + STORE_PATTERN_SUFFIX
            _cache_store(store, beam_opts, pattern)
            beamset = pattern
        patterns.append(beamset)
    return dict(beam_opts, FITSFile=patterns)
