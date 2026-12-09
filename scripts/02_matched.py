import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meteor.io import load_iq, plot_spectrum
from meteor.resample import resample_to_sps, matched_filter
from meteor.config import IQ_PATH, SYMBOL_RATE, OUT_SPS

fs, iq = load_iq(IQ_PATH)
print(f"input fs={fs}, samples={len(iq)}")

iq, fs = resample_to_sps(iq, fs, SYMBOL_RATE, OUT_SPS)
print(f"after resample: fs={fs} ({OUT_SPS} samples/symbol)")

iq = matched_filter(iq, OUT_SPS, beta=0.6, span=16)
plot_spectrum(iq, fs)