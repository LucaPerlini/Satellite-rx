"""Faster copies of your two sample-by-sample loops.

gardner_timing (timing.py) and dd_carrier_tracking (tracking.py) are
loops that touch one sample at a time. numpy is fast on whole arrays but
SLOW on single numbers: every `iq2[i]` or `np.exp(...)` on one value
costs about a microsecond of numpy bookkeeping.

The functions below are line-for-line the SAME algorithm, but they first
turn the array into a plain Python list (.tolist()) and use the `math` /
`cmath` modules, which are much faster on single numbers. Same maths, same
results (scripts/07_check_fast.py compares them), 3-9x faster.
They also work through the signal in pieces, so they need less memory.

Your originals in timing.py / tracking.py stay as they are: read those to
understand the algorithm, these are only the "speed-up" version.
"""
import cmath
import math
import numpy as np


def dd_carrier_tracking_fast(symbols, alpha=0.01, beta=0.00005, block=1 << 18):
    """Same as tracking.dd_carrier_tracking (works on 262144 symbols at a
    time, to keep the Python lists small)."""
    s = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
    out = np.zeros_like(s)
    r2 = 1 / math.sqrt(2)
    phase = 0.0
    freq = 0.0
    for a in range(0, len(s), block):
        x = s[a:a + block].tolist()
        y_block = [0j] * len(x)
        for n, sn in enumerate(x):
            y = sn * cmath.exp(-1j * phase)               # apply phase estimate
            y_block[n] = y
            # nearest QPSK point (same as tracking.qpsk_decision)
            d = complex(math.copysign(r2, y.real) if y.real else 0.0,
                        math.copysign(r2, y.imag) if y.imag else 0.0)
            e = y * d.conjugate()
            err = math.atan2(e.imag, e.real)              # = np.angle(e)
            freq += beta * err
            phase += freq + alpha * err
        out[a:a + len(x)] = y_block
    return out


def derotate_lowmem(iq, fs, f_offset, block=1 << 20):
    """Same as carrier.derotate, but done 1 million samples at a time, so
    the big temporary arrays (sample index, rotating phasor) stay small.
    Every sample gets exactly the same calculation, so the result is
    identical; only the peak memory drops (by ~0.5 GB per minute of IQ)."""
    out = np.empty(len(iq), np.complex128)
    for a in range(0, len(iq), block):
        n = np.arange(a, min(a + block, len(iq)))
        out[a:a + len(n)] = iq[a:a + len(n)] * np.exp(-1j * 2 * np.pi * f_offset * n / fs)
    return out


def matched_filter_lowmem(iq, sps, beta=0.6, span=16):
    """Same filter as resample.matched_filter (same RRC taps, same 'same'
    output), but with scipy's oaconvolve ("overlap-add"): it filters the
    signal in short pieces instead of one giant FFT over the whole minute,
    which needs much less memory. The results differ only in the last
    rounding digits (~1e-16), the decoded image is the same."""
    from scipy.signal import oaconvolve
    from meteor.resample import rrc_taps
    return oaconvolve(iq.astype(np.complex128), rrc_taps(sps, span, beta), mode="same")


#Gardner timining recovery is an algorithm that estimates timing error from 2 samples per symbol 
#one at the symbol istant and one at the midpoint between symbols. 
#Its definining property is that it's non-data-aided (it needs no known preamble)
# and it's independent of carrier pahse, so it can be used before the carrier is fully
#recovered
def gardner_timing_fast(iq2, mu_gain=0.01, block=1 << 18):
    """Same as timing.gardner_timing. To save memory it does not turn the
    WHOLE signal into a Python list at once (9 million Python numbers ~
    0.4 GB): it converts 262144 samples at a time, as the loop gets there."""
    iq2 = iq2 / np.sqrt(np.mean(np.abs(iq2) ** 2))
    n = len(iq2)
    out = []
    mu = 0.0
    i = 2
    base, x = 0, []                   # x holds samples base .. base+len(x)-1
    while i < n - 2:
        if i + 1 >= base + len(x):    # need samples up to i+1: load the next piece
            keep = i - 2              # (and keep the 2 before i)
            x = iq2[keep:min(n, keep + block)].tolist()
            base = keep
        j = i - base
        prev = (1 - mu) * x[j - 2] + mu * x[j - 1]
        mid  = (1 - mu) * x[j - 1] + mu * x[j]
        curr = (1 - mu) * x[j]     + mu * x[j + 1]
        out.append(curr)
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
