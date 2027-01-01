import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from meteor.io import load_iq
from meteor.config import IQ_PATH, SYMBOL_RATE, OUT_SPS
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate
from meteor.timing import to_2sps, gardner_timing
from meteor.tracking import dd_carrier_tracking
from meteor.fec import qpsk_soft_bits
from meteor.frames import find_ambiguity, decode_all_frames, parse_vcdu, \
    PacketAssembler, parse_packet
from meteor.image import build_images

# Which part of the recording to decode (seconds). DURATION_S = None -> to the end.
# Tip: START_S = 40, DURATION_S = 10 for a quick test.
START_S = 0
DURATION_S = None

t0 = time.time()
fs, iq = load_iq(IQ_PATH)
stop = None if DURATION_S is None else int((START_S + DURATION_S) * fs)
iq = iq[int(START_S * fs):stop]

# --- steps 1-5: your DSP chain, unchanged ---------------------------------
iq, fs = resample_to_sps(iq, fs, SYMBOL_RATE, OUT_SPS)
iq = matched_filter(iq, OUT_SPS, beta=0.6, span=16)
iq = derotate(iq, fs, coarse_freq_offset(iq, fs))
symbols = gardner_timing(to_2sps(iq, OUT_SPS), mu_gain=0.01)
symbols = dd_carrier_tracking(symbols, alpha=0.01, beta=0.00005)
print(f"[{time.time()-t0:5.1f}s] {len(symbols)} symbols")

# --- step 6a: soft bits + phase ambiguity ---------------------------------
soft = qpsk_soft_bits(symbols)
rotation, swap, n_sync = find_ambiguity(soft)
print(f"[{time.time()-t0:5.1f}s] phase: rotation={rotation*90} deg, "
      f"I/Q swap={swap} ({n_sync} sync words in test piece)")

# --- step 6b: Viterbi + sync + derandomize + Reed-Solomon -----------------
frames, st = decode_all_frames(soft, rotation, swap)
print(f"[{time.time()-t0:5.1f}s] frames passing Reed-Solomon: {st['ok']} of "
      f"~{st['expected']} expected ({st['fixed_bytes']} bytes corrected)")

# --- step 6c: frames -> packets -------------------------------------------
assembler = PacketAssembler()
packets = []
for frame in frames:
    vcdu = parse_vcdu(frame)
    if vcdu["vcid"] == 63:          # VCID 63 = fill frame, no data
        continue
    packets += [parse_packet(p) for p in assembler.push(vcdu)]
apids = sorted(set(p["apid"] for p in packets))
print(f"[{time.time()-t0:5.1f}s] {len(packets)} packets, APIDs: {apids}")

# --- step 6d: packets -> images -------------------------------------------
images, ist = build_images(packets)
print(f"[{time.time()-t0:5.1f}s] image packets decoded: {ist['ok']} ok, {ist['bad']} bad")

stamp = time.strftime("%Y%m%d_%H%M%S")
for apid, img in images.items():
    fname = f"output/channel_{apid}_{stamp}.png"
    plt.imsave(fname, img, cmap="gray")
    print(f"saved {fname}")

# false-colour composite: red = green = APID 65 (near infrared), blue = APID 64 (visible)
if 64 in images and 65 in images:
    rgb = np.dstack([images[65], images[65], images[64]])
    fname = f"output/composite_{stamp}.png"
    plt.imsave(fname, rgb)
    print(f"saved {fname}")
