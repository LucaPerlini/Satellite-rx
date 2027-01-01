"""The three slowest loops, compiled to machine code with numba.

Python reads a loop again at every turn: "what type is this? which + do I
need?". That costs about 1 microsecond per turn, and a pass has tens of
millions of turns. numba looks at a function ONCE, when it is first called,
and translates it to machine code, like a C compiler. After that one turn
costs nanoseconds. The line that asks for it is the @njit above a function.

The algorithms are the ones you know. Read the originals to understand them:
    gardner_timing       timing.py     same loop, same formulas
    dd_carrier_tracking  tracking.py   same loop, same formulas
    viterbi_decode       fec.py        same trellis. The original decodes many
                                       blocks side by side to keep numpy busy.
                                       Here one plain loop runs over the whole
                                       signal, as in the textbook.

numba only understands simple Python: numbers, numpy arrays, for, while, if.
That is why these functions have no lists, dictionaries or classes.

Without numba the receiver still works, with the slower functions
(see the end of this file). Install it with: pip install numba
"""
import cmath
import math

import numpy as np

from meteor import fast, fec

try:
    from numba import njit
except ImportError:
    njit = None


def _gardner_loop(iq2, mu_gain, out):
    """timing.gardner_timing. Writes into `out`, returns how many symbols."""
    mu, i, count = 0.0, 2, 0
    while i < len(iq2) - 2:
        prev = (1 - mu) * iq2[i - 2] + mu * iq2[i - 1]
        mid = (1 - mu) * iq2[i - 1] + mu * iq2[i]
        curr = (1 - mu) * iq2[i] + mu * iq2[i + 1]
        out[count] = curr
        count += 1
        err = (mid.real * (prev.real - curr.real) +
               mid.imag * (prev.imag - curr.imag))
        mu += mu_gain * err
        i += 2
        while mu >= 1.0:
            mu -= 1.0
            i += 1
        while mu < 0.0:
            mu += 1.0
            i -= 1
    return count


def _carrier_loop(s, alpha, beta, out):
    """tracking.dd_carrier_tracking."""
    phase, freq = 0.0, 0.0
    for n in range(len(s)):
        y = s[n] * cmath.exp(-1j * phase)
        out[n] = y
        d = complex(np.sign(y.real), np.sign(y.imag))     # nearest QPSK corner
        e = y * d.conjugate()
        err = math.atan2(e.imag, e.real)
        freq += beta * err
        phase += freq + alpha * err


def _viterbi_loop(soft, exp1, exp2, bits):
    """fec.viterbi_decode, one symbol at a time.
    exp1, exp2: the two coded bits expected on each branch (fec._EXP1, _EXP2)."""
    n = len(soft)
    metric = np.zeros(64, np.float32)
    from0, from1 = np.zeros(64, np.float32), np.zeros(64, np.float32)
    exp1a, exp1b, exp2a, exp2b = exp1[0], exp1[1], exp2[0], exp2[1]
    # which of its 2 previous states won, for every symbol and state
    won = np.zeros((n, 64), np.uint8)
    for t in range(n):
        r1, r2 = soft[t, 0], soft[t, 1]
        for p in range(32):                    # state s comes from s >> 1 ...
            from0[2 * p] = from0[2 * p + 1] = metric[p]
            from1[2 * p] = from1[2 * p + 1] = metric[p + 32]      # ... or + 32
        some = from0[0]                        # subtracted to keep numbers small
        for s in range(64):
            m0 = from0[s] + r1 * exp1a[s] + r2 * exp2a[s]
            m1 = from1[s] + r1 * exp1b[s] + r2 * exp2b[s]
            won[t, s] = m1 > m0
            metric[s] = max(m0, m1) - some
    state = np.argmax(metric)                              # walk back from the best
    for t in range(n - 1, -1, -1):
        bits[t] = state & 1
        state = (state >> 1) | (won[t, state] << 5)


if njit:
    # cache=True keeps the machine code in __pycache__ for the next run.
    _gardner_loop = njit(cache=True)(_gardner_loop)
    _carrier_loop = njit(cache=True)(_carrier_loop)
    _viterbi_loop = njit(cache=True)(_viterbi_loop)


def gardner_timing(iq2, mu_gain=0.01):
    """Same as timing.gardner_timing."""
    if not njit:
        return fast.gardner_timing_fast(iq2, mu_gain)
    iq2 = iq2 / np.sqrt(np.mean(np.abs(iq2) ** 2))
    out = np.zeros(len(iq2), np.complex128)                # more than enough room
    count = _gardner_loop(iq2.astype(np.complex128), mu_gain, out)
    return out[:count].copy()


def dd_carrier_tracking(symbols, alpha=0.01, beta=0.00005):
    """Same as tracking.dd_carrier_tracking."""
    if not njit:
        return fast.dd_carrier_tracking_fast(symbols, alpha, beta)
    s = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
    out = np.zeros(len(s), np.complex128)
    _carrier_loop(s.astype(np.complex128), alpha, beta, out)
    return out


def viterbi_decode(soft):
    """Same as fec.viterbi_decode."""
    if not njit:
        return fec.viterbi_decode(soft)
    soft = np.ascontiguousarray(soft, np.float32)
    bits = np.zeros(len(soft), np.uint8)
    _viterbi_loop(soft, fec._EXP1, fec._EXP2, bits)
    return bits
