"""Multiple-time-origin MSD and Einstein diffusion coefficient in 1e-9 m²/s."""

import numpy as np


def time_origin_msd(xyz):
    """Einstein MSD in A^2, averaged over atoms and all available time origins."""
    n, atoms, _ = xyz.shape
    paths = np.asarray(xyz, dtype=np.float64).copy()
    paths -= paths[:1].copy()
    paths -= paths.mean(axis=1, keepdims=True)
    r2 = np.einsum("tac,tac->t", paths, paths)
    prefix = np.r_[0.0, np.cumsum(r2)]
    fft_length = 1 << (2 * n - 1).bit_length()
    corr = np.zeros(n)
    for chunk in np.array_split(paths, max(1, (atoms + 31) // 32), axis=1):
        freq = np.fft.rfft(chunk, n=fft_length, axis=0)
        spectrum = (freq.real**2 + freq.imag**2).sum(axis=(1, 2))
        corr += np.fft.irfft(spectrum, n=fft_length)[:n]
    lag = np.arange(n)
    return np.maximum(
        (prefix[n] - prefix[lag] + prefix[n - lag] - 2 * corr) / ((n - lag) * atoms),
        0.0,
    )


def fit_diffusion(t, msd, low=3.0, high=15.0):
    mask = (t >= low) & (t <= high)
    # 1 A^2 / ps = 10 * 10^-9 m^2/s. D = slope/6.
    slope, intercept = np.polyfit(t[mask], msd[mask], 1)
    beta = np.polyfit(np.log(t[mask]), np.log(msd[mask]), 1)[0]
    return float(slope * 10 / 6), float(beta)
