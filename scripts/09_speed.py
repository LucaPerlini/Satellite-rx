"""How fast is each version of the three slow loops? Uses 5 seconds of made-up
signal, so it needs no recording. Run it with:  python scripts/09_speed.py"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from meteor import compiled, fast, fec, timing, tracking

N = 360_000                                    # symbols = 5 s of Meteor signal
rng = np.random.default_rng(0)
symbols = rng.choice([-1.0, 1.0], (N, 2)) @ [1, 1j]
noise = rng.normal(size=(2 * N, 2)) @ [1, 1j]
samples = np.repeat(symbols, 2) + 0.3 * noise  # 2 samples per symbol
soft = fec.qpsk_soft_bits(symbols + 0.3 * noise[:N])


def seconds(function, data):
    start = time.perf_counter()
    function(data)
    return time.perf_counter() - start


for name, data, versions in (
        ("Gardner timing", samples, (timing.gardner_timing, fast.gardner_timing_fast,
                                     compiled.gardner_timing)),
        ("carrier loop", symbols, (tracking.dd_carrier_tracking,
                                   fast.dd_carrier_tracking_fast,
                                   compiled.dd_carrier_tracking)),
        ("Viterbi", soft, (fec.viterbi_decode, compiled.viterbi_decode))):
    versions[-1](data[:1000])                  # first call: numba translates it
    times = [seconds(f, data) for f in versions]
    print(f"{name}:")
    for f, t in zip(versions, times):
        print(f"    {f.__module__ + '.' + f.__name__:38s} {t:7.3f} s "
              f"  {times[0] / t:6.0f}x   {1e9 * t / N:7.0f} ns per symbol")
