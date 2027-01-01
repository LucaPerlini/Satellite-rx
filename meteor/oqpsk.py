"""Receiver steps for OQPSK, the modulation Meteor-M2 3 and M2 4 use.

QPSK  : I and Q change at the same moment (the old Meteor-M2, and the
        sample recording in data/).
OQPSK : "O" = offset. Q changes HALF A SYMBOL LATER than I. If you read I
        and Q at the same moment, as timing.py does, one of the two is
        caught in the middle of a change, so nothing can ever decode.

The trick used here: square the signal. For OQPSK that gives two sharp
lines in the spectrum, one symbol rate apart from 2x the carrier:

        2*f - symbol_rate      and      2*f + symbol_rate

  their middle position  -> the carrier frequency f
  sum of their phases    -> the carrier phase
  difference of phases   -> the symbol timing
So one measurement replaces the Gardner loop AND the carrier loop.
"""
import numpy as np

from scipy.signal import oaconvolve

from meteor.resample import resample_to_sps, rrc_taps

SPS = 8              # samples per symbol, so half a symbol is 4 samples
BLOCK = 512          # symbols per phase/timing measurement (~7 ms)
CLEAR_DB = 15        # lines higher than this are a real signal (noise: up to ~14)
MAX_OFFSET = 8000    # look for the carrier within +-8 kHz
PIECE = 256 * BLOCK * SPS    # samples handled at a time, to use less memory


def limit_spikes(iq):
    """Turn down the samples that are much bigger than the typical (median)
    one. Electrical noise (chargers, motors, LED lamps...) comes as very
    short, very strong spikes, which can hold more power than the satellite.
    Normal samples are all turned down about the same; the bigger the spike,
    the more it shrinks. OQPSK carries its data in the PHASE, which is kept."""
    size = np.abs(iq)
    u = size / (1.2 * np.median(size) + 1e-12)
    return iq / (1 + u ** 2)


def limit_tones(iq, fs, block=1 << 20):
    """The same idea in the spectrum: a spike there is a narrow, steady tone
    (interference), while the satellite is wide and smooth. Every frequency
    well above its neighbours is turned down."""
    from scipy.ndimage import median_filter
    out = np.array(iq, dtype=np.complex64)
    for a in range(0, len(out), block):
        F = np.fft.fft(out[a:a + block])
        group = max(1, int(round(20 * len(F) / fs)))        # bins in 20 Hz
        n = len(F) // group
        power = (np.abs(F[:n * group]) ** 2).reshape(n, group).mean(axis=1)
        normal = median_filter(power, 151, mode="wrap") + 1e-12     # over 3 kHz
        ratio = power / normal
        gain = np.where(ratio > 1.6, 1 / ratio, 1.0)
        centre = (np.arange(n) + 0.5) * group
        out[a:a + block] = np.fft.ifft(F * np.interp(np.arange(len(F)), centre, gain))
    return out


def line_strength(iq, fs, symbol_rate, nfft=1 << 16):
    """For every possible carrier offset: how far the two lines stick out
    above the median, in dB. Returns (offsets in Hz, dB)."""
    S = np.abs(np.fft.fft(iq[:nfft] ** 2, nfft)) ** 2
    middle = np.arange(-int(2 * MAX_OFFSET * nfft / fs),
                       int(2 * MAX_OFFSET * nfft / fs) + 1)    # bins of 2*f
    rs = int(round(symbol_rate * nfft / fs))                   # symbol rate in bins

    def line(shift):
        power = S[(middle + shift) % nfft]
        power = power / np.median(power)
        # a line can fall between two bins: accept a neighbour too
        return np.maximum(power, np.maximum(np.roll(power, 1), np.roll(power, -1)))

    both = np.sqrt(line(-rs) * line(rs))       # high only if BOTH lines exist
    return middle * fs / nfft / 2, 10 * np.log10(both + 1e-12)


def find_lines(iq, fs, symbol_rate, nfft=1 << 16):
    """The strongest pair of lines: (dB, carrier offset in Hz).
    Pure noise gives ~11 dB."""
    offsets, db = line_strength(iq, fs, symbol_rate, nfft)
    return db.max(), offsets[db.argmax()]


def follow_doppler(times, offsets, db):
    """Find the satellite among the interference.
    The satellite comes towards us and then moves away, so its frequency
    always FALLS (2 to 30 Hz every second). Interference stays put. We try
    many falling curves, f + slope*t + bend*t^2, and keep the one that
    collects the strongest lines. db: one row per time, one column per offset.
    Returns (which times are clear, offset at each time)."""
    step = 20                                              # Hz per cell
    cell = ((offsets - offsets[0]) // step).astype(int)
    first = np.flatnonzero(np.diff(cell, prepend=-1))      # where each cell starts
    cells = np.maximum.reduceat(db, first, axis=1)         # strongest line in it
    cells = np.clip(cells - 10, 0, 10)                     # below 10 dB = noise
    t = times - times.mean()
    if np.ptp(times) > 20:
        # a cell that is strong more than half of the time is interference:
        # ignore it, and its neighbours
        fixed = np.median(cells, axis=0) > 1
        fixed = np.convolve(fixed, np.ones(5), "same") > 0
        cells = cells * ~fixed
        db = np.where(fixed[cell], -99.0, db)
    rows, n_cells = np.arange(len(t))[:, None], cells.shape[1]
    best, track = -1, None
    for slope in np.arange(-30, -1, 1.0):
        for bend in np.arange(-0.15, 0.151, 0.03):
            curve = slope * t + bend * t ** 2
            col = np.arange(n_cells)[None, :] + np.rint(curve / step).astype(int)[:, None]
            inside = (col >= 0) & (col < n_cells)
            score = (cells[rows, np.clip(col, 0, n_cells - 1)] * inside).sum(axis=0)
            if score.max() > best:
                best = score.max()
                track = offsets[0] + (score.argmax() + 0.5) * step + curve
    # exact line at each time: the strongest within 50 Hz of the curve
    near = np.where(np.abs(offsets[None, :] - track[:, None]) < 50, db, -99.0)
    return near.max(axis=1) > CLEAR_DB, offsets[near.argmax(axis=1)]


def read_between(x, t):
    """Value of x at the positions t, which fall between two samples:
    a straight line from one to the next."""
    t = np.clip(t, 0, len(x) - 1.001)
    k = t.astype(int)                          # the sample just before
    part = t - k                               # how far towards the next, 0..1
    return (1 - part) * x[k] + part * x[k + 1]


def oqpsk_symbols(iq, fs, symbol_rate):
    """IQ samples -> (symbols, carrier offset in Hz).
    Returns (None, 0) if the lines are never clear: no signal here."""
    iq = limit_tones(limit_spikes(iq), fs)
    iq, fs = resample_to_sps(iq, fs, symbol_rate, SPS)
    # the matched filter of resample.py, but in short pieces and with 32-bit
    # numbers: 24 bits of precision are plenty, the dongle only gives 8
    iq = oaconvolve(iq, rrc_taps(SPS, 16, 0.5).astype(np.float32), mode="same")

    # 1. carrier frequency every half second. The signal can fade or start
    #    late, so trust only the moments where the lines are clear, and draw
    #    a smooth curve through them (Doppler moves the frequency slowly).
    nfft = 1 << 17
    starts = np.arange(0, max(len(iq) - nfft, 1), fs // 2)
    t_f = (starts + nfft / 2) / fs                         # time of each value (s)
    pieces = [line_strength(iq[a:a + nfft], fs, symbol_rate, nfft) for a in starts]
    ok, f = follow_doppler(t_f, pieces[0][0], np.array([db for _, db in pieces]))
    if ok.sum() < 3:
        return None, 0.0
    degree = min(3, ok.sum() // 4)                         # few points: simpler curve
    curve = np.poly1d(np.polyfit(t_f[ok], f[ok], degree))
    first, last = t_f[ok].min(), t_f[ok].max()

    # One minute of signal is 36 million samples. So steps 2 and 3 work on
    # pieces of 1 million, and only keep what they need from each.

    # 2. remove the frequency. Then the two lines are at +-symbol_rate:
    #    measure them in each block
    size = BLOCK * SPS
    blocks = len(iq) // size
    iq = iq[:blocks * size]
    turn = np.exp(-2j * np.pi * np.arange(size) / SPS)
    upper, lower = np.zeros(blocks, complex), np.zeros(blocks, complex)
    angle = 0.0                                # where the last piece stopped
    for a in range(0, len(iq), PIECE):
        piece = iq[a:a + PIECE]
        now = (a + np.arange(len(piece))) / fs
        t = np.clip(now, first, last)          # no guessing outside them
        # ... but keep the slope for 2 seconds at the ends
        f_now = curve(t) + curve.deriv()(t) * np.clip(now - t, -2, 2)
        angles = angle + 2 * np.pi * np.cumsum(f_now) / fs
        angle = angles[-1]
        piece *= np.exp(-1j * angles)          # changes iq itself
        squared = (piece ** 2).reshape(-1, size)
        k = a // size
        upper[k:k + len(squared)] = (squared * turn).mean(axis=1)
        lower[k:k + len(squared)] = (squared * turn.conj()).mean(axis=1)
    window = np.hanning(11)                    # average over nearby blocks
    phase = np.unwrap(np.angle(np.convolve(upper * lower, window, "same"))) / 4
    back = np.exp(-2j * phase)
    late = np.convolve(upper * back + np.conj(lower * back), window, "same")
    delay = -np.unwrap(np.angle(late)) / (2 * np.pi) * SPS          # in samples
    centre = (np.arange(blocks) + 0.5) * size

    # 3. remove the phase, then read I on time and Q half a symbol later
    for a in range(0, len(iq), PIECE):
        piece = iq[a:a + PIECE]
        piece *= np.exp(-1j * np.interp(a + np.arange(len(piece)), centre, phase))
    t = np.arange(1, blocks * BLOCK - 2) * SPS
    t = t + np.interp(t, centre, delay)
    symbols = read_between(iq.real, t) + 1j * read_between(iq.imag, t + SPS / 2)
    return symbols, float(np.median(f))


def undo_differential(bits):
    """M2 3 / M2 4 send a 1 as "change" and a 0 as "no change" (NRZ-M).
    Comparing each bit with the previous one gives the data back."""
    return np.concatenate([bits[:1], bits[1:] ^ bits[:-1]])


def decode_oqpsk_frames(soft):
    """Soft bits -> good frames (same output as frames.decode_frames_smart).
    We do not know which arm (I or Q) comes first nor its sign, so we try
    the cases on a short piece, then decode everything with those that show
    sync words (more than one, if the phase slipped during the recording)."""
    from meteor.compiled import viterbi_decode
    from meteor.frames import (already_have, asm_correlation, find_cadus,
                               decode_cadu, CADU_BITS)
    i, q = soft[:, 0], soft[:, 1]
    cases = []
    for sign in (1, -1):
        for a, b in ((i[:-1], q[:-1]), (q[:-1], i[1:])):    # I first, Q first
            cases.append(np.stack([a, sign * b], axis=1))
            cases.append(np.stack([sign * b, a], axis=1))

    good = {}                                  # start position -> frame bytes
    stats = dict(ok=0, expected=len(soft) // CADU_BITS, from_slip=0, n_sync=0)
    tests = [int(p) for p in np.linspace(0, max(len(soft) - 20000, 0), 10)]
    for case in cases:
        hits = sum(int(np.sum(asm_correlation(undo_differential(
            viterbi_decode(case[p:p + 20000]))) >= 28)) for p in tests)
        if hits < 2:                           # real signal: ~2 per piece
            continue
        stats["n_sync"] += hits
        bits = undo_differential(viterbi_decode(case))
        for start, inverted in find_cadus(bits, min_corr=26):
            if inverted or already_have(good, start):    # NRZ-M is never inverted
                continue
            frame, rs = decode_cadu(bits, start, inverted)
            if min(rs) >= 0:                   # all 4 codewords OK
                good[start] = frame
    stats["ok"] = len(good)
    return [good[k] for k in sorted(good)], stats
