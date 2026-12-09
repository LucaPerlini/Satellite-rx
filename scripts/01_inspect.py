import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meteor.io import load_iq, plot_spectrum
from meteor.config import IQ_PATH

fs, iq = load_iq(IQ_PATH)
print(f"Sample rate: {fs} Hz, samples: {len(iq)}, duration: {len(iq)/fs:.1f} s")
plot_spectrum(iq, fs)
