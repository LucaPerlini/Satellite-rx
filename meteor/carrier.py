import numpy as np


def coarse_freq_offset(iq, fs, nfft=1 << 20):
    """Estimate QPSK carrier offset by the 4th-power method."""
    n = min(len(iq), nfft)
    x4 = iq[:n] ** 4                       # 4th power removes QPSK modulation
    X = np.fft.fftshift(np.abs(np.fft.fft(x4)))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    f_tone = f[np.argmax(X)]               # peak at 4 x the real offset
    return f_tone / 4.0


def derotate(iq, fs, f_offset):
    """Remove a frequency offset by counter-rotating the signal."""
    n = np.arange(len(iq))
    return iq * np.exp(-1j * 2 * np.pi * f_offset * n / fs)
