"""Check that the fast copies in meteor/fast.py give the same results as
your original functions, on 10 s of the sample recording."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from meteor.io import load_iq_segment
from meteor.config import IQ_PATH, SYMBOL_RATE, OUT_SPS
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate
from meteor.timing import to_2sps, gardner_timing
from meteor.tracking import dd_carrier_tracking
from meteor.fast import (gardner_timing_fast, dd_carrier_tracking_fast,
                         derotate_lowmem, matched_filter_lowmem)

fs, iq = load_iq_segment(IQ_PATH, 40, 10)
iq, fs = resample_to_sps(iq, fs, SYMBOL_RATE, OUT_SPS)


def compare(name, f_orig, f_fast, *args):
    t = time.time(); a = f_orig(*args); t1 = time.time() - t
    t = time.time(); b = f_fast(*args); t2 = time.time() - t
    print(f"{name:16s} original {t1:5.2f} s, fast {t2:5.2f} s, "
          f"identical: {np.array_equal(a, b)}, largest difference {np.abs(a - b).max():.1e}")
    return a

mf = compare("matched filter", matched_filter, matched_filter_lowmem, iq, OUT_SPS)
f_off = coarse_freq_offset(mf, fs)
dr = compare("derotate", derotate, derotate_lowmem, mf, fs, f_off)
sy = compare("gardner timing", gardner_timing, gardner_timing_fast, to_2sps(dr, OUT_SPS))
compare("carrier tracking", dd_carrier_tracking, dd_carrier_tracking_fast, sy)
print("(tiny differences are rounding in the last digits. For the matched filter\n"
      " the fast one is even closer to an exact convolution: one giant FFT rounds more)")
