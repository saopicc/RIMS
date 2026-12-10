"""
Tests of DynSpecMS.kernels.phase_and_sum_vis: the Jones-corrected sums and
their weights.

Run with: python -m pytest tests
"""
import numpy as np

from DynSpecMS.kernels.phase_and_sum_vis import phase_and_sum_directions


def _setup(rng, nant=8, nch=3, npol=4, ndir=2):
    a0, a1 = np.triu_indices(nant, 1)
    nrow = a0.size
    u, v, w = (rng.normal(0, 500., nrow) for _ in range(3))
    chan_freqs = np.linspace(600e6, 700e6, nch)
    l = rng.uniform(-0.02, 0.02, ndir)
    m = rng.uniform(-0.02, 0.02, ndir)
    n = np.sqrt(1. - l**2 - m**2)
    weights = rng.uniform(0.5, 2., (nrow, nch)).astype(np.float32)
    flag = np.zeros((nrow, nch, npol), bool)
    return a0, a1, nrow, u, v, w, chan_freqs, l, m, n, weights, flag


def test_unit_jones_matches_no_jones():
    rng = np.random.default_rng(1)
    a0, a1, nrow, u, v, w, f, l, m, n, wt, flag = _setup(rng)
    nch, ndir, nant = f.size, l.size, 8
    vis = (rng.normal(size=(nrow, nch, 4)) + 1j * rng.normal(size=(nrow, nch, 4))).astype(np.complex64)
    J = np.ones((nch, ndir, nant), np.complex64)
    ref = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n)
    out = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=J, A0s=a0, A1s=a1)
    for x, y in zip(ref, out):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_w2_gives_variance_of_corrected_data():
    """W2/W^2 must be the variance of ds/ws for unit-variance noise visibilities,
    with Jones amplitudes that differ per antenna (so A varies across rows)."""
    rng = np.random.default_rng(2)
    a0, a1, nrow, u, v, w, f, l, m, n, wt, flag = _setup(rng)
    nch, ndir, nant = f.size, l.size, 8
    amp = rng.uniform(0.05, 1.0, (nch, ndir, nant))
    J = (amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (nch, ndir, nant)))).astype(np.complex64)
    nreal = 3000
    est = []
    for _ in range(nreal):
        # complex noise with variance 1 per visibility
        vis = ((rng.normal(size=(nrow, nch, 4)) + 1j * rng.normal(size=(nrow, nch, 4))) / np.sqrt(2)).astype(np.complex64)
        ds, ws, w2s = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=J, A0s=a0, A1s=a1)
        est.append(ds / ws)
    emp = np.var(np.array(est), axis=0)
    pred = w2s / ws**2
    # 3000 realisations: the empirical variance is good to ~2.6 per cent (1 sigma)
    np.testing.assert_allclose(emp, pred, rtol=0.12)
