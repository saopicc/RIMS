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


def _rand_jones(rng, shape, xpol=0.3):
    """random complex 2x2 Jones matrices (..., 4), row-major, diagonal-dominant"""
    c = lambda s: rng.normal(size=s) + 1j * rng.normal(size=s)
    J = np.empty(shape + (4,), np.complex64)
    J[..., 0] = rng.uniform(0.05, 1.0, shape) * np.exp(1j * rng.uniform(0, 2 * np.pi, shape))
    J[..., 3] = rng.uniform(0.05, 1.0, shape) * np.exp(1j * rng.uniform(0, 2 * np.pi, shape))
    J[..., 1] = xpol * c(shape)
    J[..., 2] = xpol * c(shape)
    return J


def test_scalar_jones_as_matrix_matches_scalar_path():
    """J = j * identity (2x2) must give exactly what the scalar Jones path gives."""
    rng = np.random.default_rng(3)
    a0, a1, nrow, u, v, w, f, l, m, n, wt, flag = _setup(rng)
    nch, ndir, nant = f.size, l.size, 8
    vis = (rng.normal(size=(nrow, nch, 4)) + 1j * rng.normal(size=(nrow, nch, 4))).astype(np.complex64)
    j = (rng.uniform(0.05, 1.0, (nch, ndir, nant)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (nch, ndir, nant)))).astype(np.complex64)
    J4 = np.zeros((nch, ndir, nant, 4), np.complex64)
    J4[..., 0] = J4[..., 3] = j
    ref = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=j, A0s=a0, A1s=a1)
    out = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=J4, A0s=a0, A1s=a1)
    for x, y in zip(ref, out):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_full_jones_recovers_unpolarised_stokes_i():
    """An unpolarised point source at the first direction seen through arbitrary per-antenna 2x2 Jones matrices
    (cross-pol terms, X and Y beams differing, phases): (XX + YY)/2 of the corrected sums is exactly its flux."""
    rng = np.random.default_rng(4)
    a0, a1, nrow, u, v, w, f, l, m, n, wt, flag = _setup(rng)
    nch, ndir, nant = f.size, l.size, 8
    J4 = _rand_jones(rng, (nch, ndir, nant))
    S = 2.7
    # V_pq = S J_p J_q^H, phased so that it is a point source at direction 0
    Jm = J4[:, 0].reshape(nch, nant, 2, 2)
    V = S * np.einsum('crij,crkj->crik', Jm[:, a0], Jm[:, a1].conj())          # (nch, nrow, 2, 2)
    C = 299792458.0
    ph = np.exp(2j * np.pi * (u * l[0] + v * m[0] + w * (n[0] - 1.))[None, :] * f[:, None] / C)   # (nch, nrow)
    vis = (V.reshape(nch, nrow, 4) * ph[..., None]).transpose(1, 0, 2).astype(np.complex64)
    ds, ws, w2s = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=J4, A0s=a0, A1s=a1)
    I = 0.5 * (ds[0, :, 0] / ws[0, :, 0] + ds[0, :, 3] / ws[0, :, 3])
    np.testing.assert_allclose(I, S, rtol=2e-4)
    # the J[0,0]-only correction (the old behaviour) does not recover it when X and Y beams differ
    ds0, ws0, _ = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=np.ascontiguousarray(J4[..., 0]), A0s=a0, A1s=a1)
    I0 = 0.5 * (ds0[0, :, 0] / ws0[0, :, 0] + ds0[0, :, 3] / ws0[0, :, 3])
    assert np.max(np.abs(I0.real / S - 1)) > 0.01


def test_full_jones_w2_gives_variance_of_corrected_data():
    """W2/W^2 is the variance of ds/ws with full 2x2 Jones matrices too."""
    rng = np.random.default_rng(5)
    a0, a1, nrow, u, v, w, f, l, m, n, wt, flag = _setup(rng)
    nch, ndir, nant = f.size, l.size, 8
    J4 = _rand_jones(rng, (nch, ndir, nant))
    est = []
    for _ in range(3000):
        vis = ((rng.normal(size=(nrow, nch, 4)) + 1j * rng.normal(size=(nrow, nch, 4))) / np.sqrt(2)).astype(np.complex64)
        ds, ws, w2s = phase_and_sum_directions(vis, flag, wt, u, v, w, f, l, m, n, J=J4, A0s=a0, A1s=a1)
        est.append(ds / ws)
    np.testing.assert_allclose(np.var(np.array(est), axis=0), w2s / ws**2, rtol=0.12)


def test_jones_for_time_selects_time_domain_direction():
    """jones_for_time: nearest Jones time, the frequency domain of each channel, the target's Jones direction,
    identity outside every domain; jones_diag_for_time is its [0,0] term."""
    from DynSpecMS.kernels.t_idx_jones import jones_for_time, jones_diag_for_time
    rng = np.random.default_rng(6)
    nt, nf, na, nd = 3, 2, 4, 5
    G = (rng.normal(size=(nt, nf, na, nd, 2, 2)) + 1j * rng.normal(size=(nt, nf, na, nd, 2, 2))).astype(np.complex64)
    tm = np.array([0., 10., 20.])
    dom = np.array([[600e6, 650e6], [650e6, 700e6]])
    chans = np.array([610e6, 660e6, 720e6])
    dir_idx = np.array([4, 1])
    J = jones_for_time(G, tm, dom, chans, 11., dir_idx)
    assert J.shape == (3, 2, na, 4)
    np.testing.assert_array_equal(J[0], G[1, 0][:, dir_idx].transpose(1, 0, 2, 3).reshape(2, na, 4))
    np.testing.assert_array_equal(J[1], G[1, 1][:, dir_idx].transpose(1, 0, 2, 3).reshape(2, na, 4))
    np.testing.assert_array_equal(J[2], np.broadcast_to(np.eye(2).ravel(), (2, na, 4)))
    np.testing.assert_array_equal(jones_diag_for_time(G, tm, dom, chans, 11., dir_idx), J[..., 0])
