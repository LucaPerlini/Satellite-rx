import os

# Project root = the folder that contains meteor/, scripts/, data/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The IQ recording to analyze. Change only this line to use another file.
IQ_PATH = os.path.join(PROJECT_ROOT, "data", "LRPT_16-29-02_137900kHz.wav")

# Meteor LRPT signal parameters
SYMBOL_RATE = 72000  # symbols per second
OUT_SPS = 4          # samples per symbol after resampling


# ===========================================================================
# YOUR GROUND STATION  <-- change these 3 numbers if you move the antenna
# ===========================================================================
# Tip: right-click a spot in Google Maps / OpenStreetMap to read lat, lon.
STATION_NAME = "Fano, Italy"
STATION_LAT = 43.843      # degrees, positive = North, negative = South
STATION_LON = 13.019      # degrees, positive = East,  negative = West
STATION_ELEV_M = 12       # metres above sea level (a rough value is fine)


# ===========================================================================
# Which passes to record
# ===========================================================================
MIN_MAX_ELEVATION = 20    # skip passes whose highest point is below this (deg).
                          # Low passes are short and noisy, rarely worth it.
HORIZON_DEG = 0           # record from when the satellite rises above this
                          # elevation until it drops below it again (deg)


# ===========================================================================
# Satellites (one small "profile" per satellite)
# ===========================================================================
# To add a satellite later: copy one block, change the values, done.
#   name        : just for printing and file names
#   norad_id    : the satellite's catalogue number, used to download its TLE
#                 (orbit data) from the internet
#   freq_hz     : downlink centre frequency
#   symbol_rate : LRPT symbol rate (72000 normal, 80000 on some days)
#   enabled     : False = ignore this satellite
# The Russian operators sometimes switch a satellite to 137.1 MHz or to
# 80k mode, or turn LRPT off. If passes stop decoding, check the current
# status (see README) and edit freq_hz / symbol_rate here.
SATELLITES = [
    dict(name="METEOR-M2 3", norad_id=57166, freq_hz=137_900_000,
         symbol_rate=72000, enabled=True),
    dict(name="METEOR-M2 4", norad_id=59051, freq_hz=137_900_000,
         symbol_rate=72000, enabled=True),
]


# ===========================================================================
# RTL-SDR capture settings
# ===========================================================================
SDR_SAMPLE_RATE = 1_500_000   # rate rtl_sdr records at (one the dongle handles well)
DECIMATION = 8                # low-pass filter, then keep 1 sample out of 8:
WAV_SAMPLE_RATE = SDR_SAMPLE_RATE // DECIMATION   # = 187 500 Hz, like the sample file
SDR_GAIN = 40                 # tuner gain in dB. 0 = automatic gain.
SDR_PPM = 0                   # frequency error of your dongle (0 is fine for TCXO dongles)

# Where things are saved
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")  # captured .wav files
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")          # decoded images
TLE_DIR = os.path.join(PROJECT_ROOT, "data", "tle")        # downloaded orbit data
