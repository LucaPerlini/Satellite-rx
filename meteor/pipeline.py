"""The whole receiver as one function: IQ .wav file in, images out.

This is the same chain as scripts/06_decode.py (your steps 1-6), only
wrapped so the commands in meteor/__main__.py can call it, and run piece
by piece ("chunks"), because a full 15-minute pass is too big to push
through the DSP chain in one go (105 s already needs ~2.5 GB of RAM).

    file -> chunk 1 -> steps 1-6c -> packets --\
         -> chunk 2 -> steps 1-6c -> packets ---+-> step 6d: build_images -> PNGs
         -> ...                              --/

Each chunk is decoded on its own (own frequency estimate, own phase
ambiguity: that even helps, because Doppler changes during the pass).
Images are placed by the packets' time stamps, so the packets of all
chunks simply go into one list and build_images puts them in place.
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")                 # save PNGs without opening a window
import matplotlib.pyplot as plt

from meteor.io import wav_info, load_iq_segment
from meteor.config import SYMBOL_RATE, OUT_SPS, OUTPUT_DIR
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate
from meteor.timing import to_2sps, gardner_timing
from meteor.tracking import dd_carrier_tracking
from meteor.fec import qpsk_soft_bits
from meteor.frames import find_ambiguity, decode_all_frames, parse_vcdu, \
    PacketAssembler, parse_packet
from meteor.image import build_images

CHUNK_S = 60      # seconds of recording decoded at a time (~1.5 GB RAM)
OVERLAP_S = 3     # chunks overlap a little, so no frame is lost at a cut
                  # (and the loops have time to lock at the start of a chunk)


def decode_chunk(iq, fs, symbol_rate=SYMBOL_RATE, log=print):
    """Steps 1-6c of scripts/06_decode.py on one piece of IQ.
    Returns the list of packets found (empty list = nothing decodable)."""
    # --- steps 1-5: your DSP chain, unchanged ------------------------------
    iq, fs = resample_to_sps(iq, fs, symbol_rate, OUT_SPS)
    iq = matched_filter(iq, OUT_SPS, beta=0.6, span=16)
    iq = derotate(iq, fs, coarse_freq_offset(iq, fs))
    symbols = gardner_timing(to_2sps(iq, OUT_SPS), mu_gain=0.01)
    symbols = dd_carrier_tracking(symbols, alpha=0.01, beta=0.001)

    # --- step 6a: soft bits + phase ambiguity ------------------------------
    soft = qpsk_soft_bits(symbols)
    rotation, swap, n_sync = find_ambiguity(soft)
    if n_sync == 0:
        # no sync word at all: just noise (satellite still low, or no signal)
        log("    no signal found, skipping")
        return []

    # --- step 6b: Viterbi + sync + derandomize + Reed-Solomon --------------
    frames, st = decode_all_frames(soft, rotation, swap)
    log(f"    phase {rotation*90} deg, I/Q swap={swap}: "
        f"{st['ok']} of ~{st['expected']} frames pass Reed-Solomon")

    # --- step 6c: frames -> packets ----------------------------------------
    assembler = PacketAssembler()
    packets = []
    for frame in frames:
        vcdu = parse_vcdu(frame)
        if vcdu["vcid"] == 63:          # VCID 63 = fill frame, no data
            continue
        packets += [parse_packet(p) for p in assembler.push(vcdu)]
    return packets


def save_images(images, out_folder):
    """Save each channel as a grey PNG, plus a false-colour composite
    (same recipe as 06_decode.py). Returns the list of saved file names."""
    os.makedirs(out_folder, exist_ok=True)
    saved = []
    for apid, img in sorted(images.items()):
        fname = os.path.join(out_folder, f"channel_{apid}.png")
        plt.imsave(fname, img, cmap="gray")
        saved.append(fname)
    # false-colour composite: red = green = APID 65 (near infrared), blue = APID 64 (visible)
    if 64 in images and 65 in images:
        rgb = np.dstack([images[65], images[65], images[64]])
        fname = os.path.join(out_folder, "composite.png")
        plt.imsave(fname, rgb)
        saved.append(fname)
    return saved


def decode_file(path, symbol_rate=SYMBOL_RATE, start_s=0, duration_s=None,
                out_folder=None, log=print):
    """Decode a recorded IQ .wav (stereo, left = I, right = Q, any sample
    rate) and save the images in out_folder (default: output/<file name>/).
    Returns the list of saved image files (empty if nothing decoded)."""
    t0 = time.time()
    fs, length_s = wav_info(path)
    stop_s = length_s if duration_s is None else min(length_s, start_s + duration_s)
    if out_folder is None:
        name = os.path.splitext(os.path.basename(path))[0]
        out_folder = os.path.join(OUTPUT_DIR, name)
    log(f"Decoding {path}")
    log(f"  {fs} Hz, {length_s:.1f} s long, decoding {start_s:.0f}-{stop_s:.0f} s "
        f"in chunks of {CHUNK_S} s, symbol rate {symbol_rate}")

    packets = []
    t = start_s
    while stop_s - t > 2 * OVERLAP_S:              # ignore a tiny leftover
        n = min(CHUNK_S + OVERLAP_S, stop_s - t)
        log(f"[{time.time()-t0:5.0f}s] chunk {t:.0f}-{t+n:.0f} s")
        fs, iq = load_iq_segment(path, t, n)
        packets += decode_chunk(iq, fs, symbol_rate, log)
        del iq                                     # free the memory now
        t += CHUNK_S

    # the overlap means a few packets were decoded twice: keep one of each
    unique = {(p["apid"], p["ms"], p["seq"]): p for p in packets}
    packets = sorted(unique.values(), key=lambda p: p["ms"])
    apids = sorted(set(p["apid"] for p in packets))
    log(f"[{time.time()-t0:5.0f}s] {len(packets)} packets, APIDs: {apids}")

    # --- step 6d: packets -> images ----------------------------------------
    images, ist = build_images(packets)
    log(f"[{time.time()-t0:5.0f}s] image packets decoded: "
        f"{ist['ok']} ok, {ist['bad']} bad")
    if not images:
        log("No image decoded.")
        return []
    saved = save_images(images, out_folder)
    for f in saved:
        log(f"saved {f}")
    return saved
