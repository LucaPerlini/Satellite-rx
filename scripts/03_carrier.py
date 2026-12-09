import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meteor.io import load_iq, plot_spectrum
from meteor.config import IQ_PATH, SYMBOL_RATE, OUT_SPS
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate

fs, iq = load_iq(IQ_PATH)
iq, fs = resample_to_sps(iq, fs, SYMBOL_RATE, OUT_SPS)
iq = matched_filter(iq, OUT_SPS, beta=0.6, span=16)

foff = coarse_freq_offset(iq, fs)
print(f"estimated carrier offset: {foff:.1f} Hz")

iq = derotate(iq, fs, foff)
plot_spectrum(iq, fs)      # should now be centered on 0
