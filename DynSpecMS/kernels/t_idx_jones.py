"""
- jones_for_time(G, tm, freq_domains, chan_freqs, time_value, dir_idx)
    -> J (nChan, nDir, nAnt, 4) complex64
    Full 2x2 Jones matrix (flattened row-major: 00, 01, 10, 11) of the Jones
    solution time nearest to `time_value`, expanded from Jones frequency
    domains to visibility channels and selected for the Jones direction
    `dir_idx[k]` attached to each target k.

The kernel (phase_and_sum_vis) turns the pair of Jones matrices of each
baseline into the Stokes I gain g_pq = tr(J_p J_q^H) / 2, which is exact for an
unpolarised source whatever the polarisation frame, feed swap or parallactic
rotation folded into J. Using J[0,0] alone instead (as before) gives the XX
gain, which differs from the Stokes I gain wherever the X and Y beams differ.

Done in numpy on the worker: only the (nFreqJones, nAnt, nDirJones, 2, 2)
slice of the shared G array for the current time is touched, so the full Jones
cube is never copied per time step.

Assumptions about G, tm and freq_domains (match what's produced by
ClassDynSpecMS.setJones in DicoJones):
- G shape == (nTimeJones, nFreqJones, nAnt, nDirJones, 2, 2)
- tm shape == (nTimeJones,)
- freq_domains shape == (nFreqJones, 2) of (nu0, nu1) in Hz
"""
from __future__ import division

import numpy as np


def jones_for_time(G, tm, freq_domains, chan_freqs, time_value, dir_idx):
    """
    Parameters
    ----------
    G : (nTimeJones, nFreqJones, nAnt, nDirJones, 2, 2) complex
    tm : (nTimeJones,) Jones time centroids
    freq_domains : (nFreqJones, 2) Jones frequency domains [nu0, nu1) in Hz
    chan_freqs : (nChan,) visibility channel frequencies in Hz
    time_value : scalar, same units as tm
    dir_idx : (nDir,) int, Jones direction index for each target direction

    Returns
    -------
    J : (nChan, nDir, nAnt, 4) complex64
        J[c, k, a] is the 2x2 Jones matrix G[iT, iF, a, dir_idx[k]], flattened
        row-major, of the frequency domain iF that contains channel c. If
        several domains contain c (not the usual case) their matrices are
        multiplied, later domains on the left. Channels outside every domain
        get the identity, i.e. are left uncorrected.
    """
    chan_freqs = np.asarray(chan_freqs).ravel()
    freq_domains = np.asarray(freq_domains).reshape((-1, 2))
    dir_idx = np.asarray(dir_idx)

    iTJones = np.argmin(np.abs(tm - time_value))
    # (nFreqJones, nDir, nAnt, 2, 2) - only the slice for this time step is read
    Gt = np.ascontiguousarray(G[iTJones][:, :, dir_idx].transpose((0, 2, 1, 3, 4)))
    nDir, nAnt = Gt.shape[1:3]

    # (nFreqJones, nChan) channel membership of each frequency domain
    inDomain = (chan_freqs[None, :] >= freq_domains[:, 0:1]) & (chan_freqs[None, :] < freq_domains[:, 1:2])
    nDomPerChan = inDomain.sum(axis=0)

    if np.all(nDomPerChan <= 1):
        # usual case: domains don't overlap, a single gather does it
        iDom = np.argmax(inDomain, axis=0)
        J = Gt[iDom].astype(np.complex64, copy=False)  # Gt[iDom] is already a fresh copy
        J[nDomPerChan == 0] = np.eye(2, dtype=np.complex64)
    else:
        # overlapping domains are applied one after the other
        J = np.broadcast_to(np.eye(2, dtype=np.complex64), (chan_freqs.size, nDir, nAnt, 2, 2)).copy()
        for iFJones in np.where(inDomain.any(axis=1))[0]:
            J[inDomain[iFJones]] = np.matmul(Gt[iFJones], J[inDomain[iFJones]])
    return J.reshape((chan_freqs.size, nDir, nAnt, 4))


def jones_diag_for_time(G, tm, freq_domains, chan_freqs, time_value, dir_idx):
    """The J[0,0] term only, (nChan, nDir, nAnt): kept for reference and tests.
    RIMS itself uses jones_for_time and the Stokes I gain."""
    J = jones_for_time(G, tm, freq_domains, chan_freqs, time_value, dir_idx)
    return np.ascontiguousarray(J[..., 0])
