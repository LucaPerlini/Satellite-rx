import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meteor.io import load_iq, plot_constellation
from meteor.config import IQ_PATH, SYMBOL_RATE, OUT_SPS
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate
from meteor.timing import to_2sps, gardner_timing
from meteor.tracking import dd_carrier_tracking, evm

fs, iq = load_iq(IQ_PATH)
iq, fs = resample_to_sps(iq, fs, SYMBOL_RATE, OUT_SPS)
iq = matched_filter(iq, OUT_SPS, beta=0.6, span=16)
iq = derotate(iq, fs, coarse_freq_offset(iq, fs))

symbols = gardner_timing(to_2sps(iq, OUT_SPS), mu_gain=0.01)
symbols = dd_carrier_tracking(symbols, alpha=0.01, beta=0.00005)
print(f"EVM: {evm(symbols):.1f}%")
plot_constellation(symbols[3_000_000:3_020_000])
