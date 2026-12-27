"""Automatic gain choice for the RTL-SDR.

Too little gain: the weak satellite signal drowns in the dongle's own noise.
Too much gain: strong signals nearby (FM radio, pagers, airport radio)
push the 8-bit samples to their limits, 0 or 255 ("clipping"), and that
distortion ruins everything, including the satellite.

So the best gain is the HIGHEST gain that does not clip. We find it with
a few very short test recordings (0.3 s each) just before the pass starts,
while the satellite is still below the horizon: at that moment the dongle
hears exactly the noise and interference it will hear during the pass.

For each gain, from high to low:
    clip  = fraction of samples at 0/1 or 254/255 (the 8-bit limits)
    level = RMS of the samples, 1.0 = full scale
and we take the first gain with clip < MAX_CLIP and level < MAX_LEVEL
(some headroom left for interference that comes and goes).
"""
import subprocess
import numpy as np

from meteor import config

# Gains (dB) the usual R820T / R828D tuner offers (from `rtl_test`), a subset
# from high to low: enough to find a good one quickly.
TEST_GAINS = [49.6, 44.5, 40.2, 36.4, 32.8, 28.0, 22.9, 16.6, 8.7, 0.9]
MAX_CLIP = 0.0005        # at most 0.05 % clipped samples
MAX_LEVEL = 0.30         # RMS at most 30 % of full scale (~ -10 dBFS)
TEST_SECONDS = 0.3


def measure(freq_hz, gain):
    """Record TEST_SECONDS at `gain`. Returns (clip fraction, RMS level)."""
    n = int(TEST_SECONDS * config.SDR_SAMPLE_RATE)
    cmd = ["rtl_sdr", "-f", str(int(freq_hz)), "-s", str(config.SDR_SAMPLE_RATE),
           "-g", str(gain), "-n", str(n), "-"]
    if config.SDR_PPM:
        cmd[-1:-1] = ["-p", str(config.SDR_PPM)]
    raw = subprocess.run(cmd, capture_output=True, timeout=20).stdout
    b = np.frombuffer(raw, np.uint8)[len(raw) // 5:]    # skip the start: the
    if len(b) < 1000:                                   # tuner is still settling
        raise RuntimeError("rtl_sdr gave no samples (dongle plugged in? busy?)")
    clip = np.mean((b <= 1) | (b >= 254))
    level = np.sqrt(np.mean(((b.astype(np.float32) - 127.5) / 127.5) ** 2))
    return float(clip), float(level)


def tune_gain(freq_hz, log=print):
    """Try TEST_GAINS from high to low, return the first good one."""
    log(f"  gain tuning at {freq_hz/1e6:.3f} MHz:")
    for g in TEST_GAINS:
        clip, level = measure(freq_hz, g)
        good = clip < MAX_CLIP and level < MAX_LEVEL
        log(f"    gain {g:4.1f} dB: level {100*level:4.1f} %, clipped "
            f"{100*clip:6.3f} %  {'<- OK, using this' if good else ''}")
        if good:
            return g
    log("    every gain clips: strong interference nearby? Using the lowest.")
    return TEST_GAINS[-1]


def choose_gain(freq_hz, log=print):
    """The gain to record with, following config.SDR_GAIN:
    "tune" -> tune_gain (falls back to GAIN_FALLBACK if that fails),
    a number -> that number (0 = the dongle's automatic gain)."""
    if config.SDR_GAIN != "tune":
        return config.SDR_GAIN
    try:
        return tune_gain(freq_hz, log)
    except Exception as e:
        log(f"  gain tuning failed ({e}), using {config.GAIN_FALLBACK} dB")
        return config.GAIN_FALLBACK
