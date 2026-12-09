import numpy as np
from math import gcd
from scipy.signal import resample_poly


def to_2sps(iq, sps):
    """Resample to exactly 2 samples/symbol (what Gardner expects)."""
    g = gcd(2, sps)
    return resample_poly(iq, 2 // g, sps // g)


def gardner_timing(iq2, mu_gain=0.01):
    """Gardner symbol timing recovery at 2 sps, linear interpolation.
    Input: 2 sps complex. Output: 1 complex sample per symbol."""
    iq2 = iq2 / np.sqrt(np.mean(np.abs(iq2) ** 2))
    out = []
    mu = 0.0                      # fractional sample offset in [0,1)
    i = 2
    while i < len(iq2) - 2:
        prev = (1 - mu) * iq2[i - 2] + mu * iq2[i - 1]   # previous symbol
        mid  = (1 - mu) * iq2[i - 1] + mu * iq2[i]       # halfway point
        curr = (1 - mu) * iq2[i]     + mu * iq2[i + 1]   # current symbol
        out.append(curr)
        # Gardner error: mid * (prev - curr). If we sample too late, err < 0
        # and mu goes down (sample earlier); too early -> err > 0 -> later.
        err = (mid.real * (prev.real - curr.real) +
               mid.imag * (prev.imag - curr.imag))
        mu += mu_gain * err
        step = 2
        while mu >= 1.0:
            mu -= 1.0; step += 1
        while mu < 0.0:
            mu += 1.0; step -= 1
        i += step
    return np.array(out)
