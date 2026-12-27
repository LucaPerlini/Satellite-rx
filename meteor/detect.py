"""Is there a Meteor signal in this recording at all?

A full decode takes about 40 s per minute of recording. If the satellite
was off, or the antenna unplugged, that is time wasted on pure noise. So
before decoding, `auto` runs this quick check (a few seconds).

How: the same trick as your coarse carrier step (carrier.py). Raising a
QPSK signal to the 4th power removes the modulation and leaves a single
tone, a sharp peak in the spectrum. Noise has no such peak. We measure
how far the highest peak sticks out above the typical (median) level, in
dB, on short pieces spread over the recording, and keep the best piece
(the satellite is strongest in the middle of the pass).

    pure noise                          -> ~12.5 dB (the highest of 65536
                                           random bins is that far above median)
    sample + noise, barely decoding     -> ~21 dB (75 % of frames)
    sample + more noise, nothing decodes-> ~15 dB
    the sample recording as it is       -> 30-38 dB
(measured by adding noise to the sample). These numbers are for QPSK.
M2 3 and M2 4 send OQPSK and use another test (oqpsk.find_lines): noise
~11 dB, barely decoding ~15 dB. The limit, config.SIGNAL_MIN_DB, is 14 dB.
"""
import numpy as np
from meteor.io import wav_info, load_iq_segment
from meteor.oqpsk import find_lines, limit_spikes


def peak_db(iq, nfft=1 << 16):
    """How far the 4th-power tone sticks out above the median, in dB."""
    x4 = iq[:nfft] ** 4
    S = np.abs(np.fft.fft(x4)) ** 2
    return 10 * np.log10(S.max() / np.median(S))


def signal_strength(path, pieces=12, piece_s=1.0, sat=None):
    """Best peak_db over `pieces` short pieces spread over the file.
    Returns (best dB, list of (time s, dB)).
    sat: satellite profile. OQPSK ones use the two-line test of oqpsk.py,
    which sees a weaker signal (noise ~11 dB, still decodes at ~15 dB)."""
    fs, length = wav_info(path)
    results = []
    for t in np.linspace(0, max(length - piece_s, 0), pieces):
        fs, iq = load_iq_segment(path, t, piece_s)
        if len(iq) > 1000:
            if sat and sat.get("modulation") == "oqpsk":
                db = find_lines(limit_spikes(iq), fs, sat["symbol_rate"])[0]
            else:
                db = peak_db(iq)
            results.append((float(t), float(db)))
    best = max((db for _, db in results), default=0.0)
    return best, results
