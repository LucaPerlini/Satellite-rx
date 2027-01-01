"""The whole receiver as one function: IQ .wav file in, pictures out.

This is the same chain as scripts/06_decode.py (your steps 1-6), only
wrapped so the commands in meteor/__main__.py can call it, and run piece
by piece ("chunks"), because a full 15-minute pass is too big to push
through the DSP chain in one go.

    file -> chunk 1 -> steps 1-6c -> packets --\
         -> chunk 2 -> steps 1-6c -> packets ---+-> step 6d: build_images
         -> ...                              --/        |
                                                        v
            fill gaps -> channels + RGB recipes + map -> pass folder

Each chunk is decoded on its own (own frequency estimate, own phase
ambiguity: that even helps, because Doppler changes during the pass).
Images are placed by the packets' time stamps, so the packets of all
chunks simply go into one list and build_images puts them in place.

Everything of one decode goes into one folder, output/<time>_<name>/:
    channel_64.png ...   each channel (gaps filled, see products.py)
    composite.png ...    the RGB recipes (config.RGB_RECIPES)
    map_*.png            georeferenced versions (if satellite + date known)
    quicklook.jpg        small preview
    log.txt              what happened: frames, EVM, completeness
"""
import os
import re
import time
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")                 # save PNGs without opening a window
import matplotlib.pyplot as plt

from meteor import config
from meteor.io import wav_info, load_iq_segment
from meteor.resample import resample_to_sps
from meteor.carrier import coarse_freq_offset
from meteor.timing import to_2sps
from meteor.tracking import evm
from meteor.fast import gardner_timing_fast, dd_carrier_tracking_fast, \
    derotate_lowmem, matched_filter_lowmem
from meteor.fec import qpsk_soft_bits
from meteor.frames import find_ambiguity, decode_frames_smart, parse_vcdu, \
    PacketAssembler, parse_packet
from meteor.oqpsk import oqpsk_symbols, decode_oqpsk_frames
from meteor.image import build_images
from meteor.products import fill_gaps, make_rgb, save_quicklook

OVERLAP_S = 3     # chunks overlap a little, so no frame is lost at a cut
                  # (and the loops have time to lock at the start of a chunk)


class Log:
    """print() that also remembers every line, to save them in log.txt."""
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text)
        self.lines.append(str(text))


def decode_chunk(iq, fs, symbol_rate, log=print, modulation="qpsk"):
    """Steps 1-6c of scripts/06_decode.py on one piece of IQ.
    Returns (packets, info): the packets found (maybe none) and a dict
    with the numbers for the log (EVM, frames...)."""
    if modulation == "oqpsk":                 # M2 3 and M2 4, see oqpsk.py
        return decode_chunk_oqpsk(iq, fs, symbol_rate, log)
    # --- steps 1-5: your DSP chain (fast / low-memory copies, see fast.py) -
    iq, fs = resample_to_sps(iq, fs, symbol_rate, config.OUT_SPS)
    iq = matched_filter_lowmem(iq, config.OUT_SPS, beta=0.6, span=16)
    f_off = coarse_freq_offset(iq, fs)
    iq = derotate_lowmem(iq, fs, f_off)       # = derotate, less memory
    symbols = gardner_timing_fast(to_2sps(iq, config.OUT_SPS), mu_gain=0.01)
    del iq
    symbols = dd_carrier_tracking_fast(symbols, alpha=0.01, beta=0.00005)
    info = dict(evm=evm(symbols), freq_offset=f_off, ok=0,
                expected=len(symbols) // 8192, from_slip=0)

    # --- step 6a: soft bits + phase ambiguity ------------------------------
    soft = qpsk_soft_bits(symbols)
    rotation, swap, n_sync = find_ambiguity(soft)
    if n_sync == 0:
        # no sync word at all: just noise (satellite still low, or no signal)
        log(f"    EVM {info['evm']:.0f} %, no signal found, skipping")
        return [], info

    # --- step 6b: Viterbi + sync + derandomize + Reed-Solomon --------------
    frames, st = decode_frames_smart(soft, rotation, swap)
    info.update(ok=st["ok"], expected=st["expected"], from_slip=st["from_slip"])
    log(f"    EVM {info['evm']:.0f} %, offset {f_off:+.0f} Hz, phase {rotation*90} deg, "
        f"I/Q swap={swap}: {st['ok']} of ~{st['expected']} frames pass "
        f"Reed-Solomon ({st['from_slip']} rescued after a cycle slip)")

    return frames_to_packets(frames), info


def decode_chunk_oqpsk(iq, fs, symbol_rate, log=print):
    """Same job as decode_chunk, for OQPSK satellites (meteor/oqpsk.py)."""
    symbols, f_off = oqpsk_symbols(iq, fs, symbol_rate)
    if symbols is None:                       # saves the slow Viterbi on noise
        log("    no signal in this chunk, skipping")
        return [], dict(evm=float("nan"), freq_offset=0.0, ok=0,
                        expected=int(len(iq) / fs * symbol_rate) // 8192, from_slip=0)
    frames, st = decode_oqpsk_frames(qpsk_soft_bits(symbols))
    info = dict(evm=evm(symbols), freq_offset=f_off, ok=st["ok"],
                expected=st["expected"], from_slip=0)
    if st["n_sync"] == 0:
        log(f"    EVM {info['evm']:.0f} %, no signal found, skipping")
        return [], info
    log(f"    EVM {info['evm']:.0f} %, offset {f_off:+.0f} Hz, OQPSK: "
        f"{st['ok']} of ~{st['expected']} frames pass Reed-Solomon")
    return frames_to_packets(frames), info


def frames_to_packets(frames):
    """Step 6c: put the packets back together from the frames."""
    assembler = PacketAssembler()
    packets = []
    for frame in frames:
        vcdu = parse_vcdu(frame)
        if vcdu["vcid"] == 63:          # VCID 63 = fill frame, no data
            continue
        packets += [parse_packet(p) for p in assembler.push(vcdu)]
    return packets


def clean_packets(packets):
    """Remove duplicates (chunks overlap) and packets with a crazy time stamp
    (a damaged packet could say 03:00 in a 21:00 pass, and build_images would
    make an image hours tall). Returns the packets sorted by time."""
    # The stamps are milliseconds of the satellite's day, so a pass across its
    # midnight jumps from 86 400 000 back to 0: undo that.
    day = 24 * 3600 * 1000
    before = sum(p["ms"] > day - 30 * 60000 for p in packets)   # 23:30-24:00
    after = sum(p["ms"] < 30 * 60000 for p in packets)          # 00:00-00:30
    if min(before, after) > 20:                 # really both, not 1 bad packet
        packets = [dict(p, ms=p["ms"] + day) if p["ms"] < day / 2 else p
                   for p in packets]
    unique = {(p["apid"], p["ms"], p["seq"]): p for p in packets}
    packets = sorted(unique.values(), key=lambda p: p["ms"])
    if not packets:
        return packets
    mid = np.median([p["ms"] for p in packets])
    return [p for p in packets if abs(p["ms"] - mid) < 20 * 60 * 1000]   # 20 min


def output_folder(path):
    """output/<time>_<name>/. Recordings made by `auto`/`record` already start
    with their time (20261209_2050_METEOR-M2-3.wav), so they keep their name."""
    name = os.path.splitext(os.path.basename(path))[0]
    if not re.match(r"\d{8}_\d{4}", name):
        name = datetime.now().strftime("%Y%m%d_%H%M%S_") + name
    return os.path.join(config.OUTPUT_DIR, name)


def save_png(fname, img, log):
    if img.ndim == 2:
        plt.imsave(fname, img, cmap="gray", vmin=0, vmax=255)
    else:
        plt.imsave(fname, img)
    log(f"saved {fname}")


def decode_file(path, sat=None, start_s=0, duration_s=None, out_folder=None,
                pass_start=None, recipes=None, time_known=True, modulation=None):
    """Decode a recorded IQ .wav (stereo, left = I, right = Q, any sample
    rate) into a pass folder (see the top of this file).
      sat        : satellite profile from config.SATELLITES (symbol rate,
                   name; and the orbit for the map). None = no map.
      pass_start : UTC datetime of the recording start (date for the map).
      recipes    : RGB recipe names (default config.RGB_RECIPES).
      time_known : False if pass_start is only a date (no time check).
      modulation : "qpsk" or "oqpsk" (default: the satellite's, else qpsk).
    Never gives up because of a bad chunk: whatever decoded is saved.
    Returns a summary dict (also used for the notification)."""
    t0 = time.time()
    log = Log()
    symbol_rate = sat["symbol_rate"] if sat else config.SYMBOL_RATE
    modulation = modulation or (sat.get("modulation", "qpsk") if sat else "qpsk")
    fs, length_s = wav_info(path)
    stop_s = length_s if duration_s is None else min(length_s, start_s + duration_s)
    out_folder = out_folder or output_folder(path)
    os.makedirs(out_folder, exist_ok=True)
    log(f"Decoding {path}")
    log(f"  {fs} Hz, {length_s:.1f} s long, decoding {start_s:.0f}-{stop_s:.0f} s "
        f"in chunks of {config.CHUNK_S} s, symbol rate {symbol_rate}, {modulation}")

    packets, infos = [], []
    t = start_s
    while t < stop_s:
        n = config.CHUNK_S + OVERLAP_S
        if stop_s - (t + n) < 2 * OVERLAP_S:       # only a tiny piece would be
            n = stop_s - t                         # left: take it in this chunk
        log(f"[{time.time()-t0:5.0f}s] chunk {t:.0f}-{t+n:.0f} s")
        try:
            fs, iq = load_iq_segment(path, t, n)
            p, info = decode_chunk(iq, fs, symbol_rate, log, modulation)
            del iq                                 # free the memory now
            packets += p
            infos.append(info)
        except Exception as e:                     # a bad chunk must not
            log(f"    ERROR in this chunk, skipped: {e!r}")   # kill the pass
        if t + n >= stop_s:
            break
        t += config.CHUNK_S

    packets = clean_packets(packets)
    apids = sorted(set(p["apid"] for p in packets))
    log(f"[{time.time()-t0:5.0f}s] {len(packets)} packets, APIDs: {apids}")

    # --- step 6d: packets -> images ----------------------------------------
    images, ist = build_images(packets)
    log(f"[{time.time()-t0:5.0f}s] image packets decoded: "
        f"{ist['ok']} ok, {ist['bad']} bad")

    # how complete is it? (pieces received / pieces in the image, per channel)
    complete = {a: float(ist["received"][a].mean()) for a in images}
    saved = []
    if images:
        if config.FILL_GAPS:
            filled = {}
            for a, img in images.items():
                filled[a], n_i, n_g = fill_gaps(img, ist["received"][a],
                                                config.FILL_MAX_LINES)
                log(f"  channel {a}: {100*complete[a]:.1f} % received, "
                    f"filled {n_i} small gaps, {n_g} long gap pieces painted grey")
            images = filled
        for a, img in sorted(images.items()):
            fname = os.path.join(out_folder, f"channel_{a}.png")
            save_png(fname, img, log)
            saved.append(fname)
        rgbs = make_rgb(images, recipes or config.RGB_RECIPES)
        for name, rgb in rgbs.items():
            fname = os.path.join(out_folder, f"{name}.png")
            save_png(fname, rgb, log)
            saved.append(fname)
        # quicklook: the first recipe we could make, else the first channel
        best = next(iter(rgbs.values()), None)
        if best is None:
            best = images[min(images)]
        save_quicklook(best, os.path.join(out_folder, "quicklook.jpg"))
        # map (georeferencing), optional: needs the satellite and the date
        if config.MAKE_MAP and sat is not None:
            try:
                from meteor.georef import make_maps
                saved += make_maps(images, rgbs, packets, sat, pass_start,
                                   out_folder, log, time_known)
            except Exception as e:
                log(f"  map skipped: {e}")
    else:
        log("No image decoded (no signal, or too weak). See the numbers above.")
        if sat is None and modulation == "qpsk":
            log("M2 3 and M2 4 send OQPSK: for them add --sat 'M2 3' or --sat 'M2 4'.")

    # --- summary + log.txt -------------------------------------------------
    ok = sum(i["ok"] for i in infos)
    expected = sum(i["expected"] for i in infos)
    evms = [i["evm"] for i in infos if i["ok"] > 0]
    summary = dict(
        satellite=sat["name"] if sat else "unknown",
        file=path, folder=out_folder,
        pass_start=(pass_start.strftime("%Y-%m-%d %H:%M UTC" if time_known else "%Y-%m-%d")
                    if pass_start else "unknown"),
        frames_ok=ok, frames_expected=expected,
        evm=float(np.median(evms)) if evms else None,
        channels=sorted(images), completeness=complete,
        products=[os.path.basename(f) for f in saved],
        seconds=time.time() - t0)
    write_log(summary, infos, log.lines, out_folder)
    return summary


def write_log(s, infos, lines, out_folder):
    """log.txt: a short summary on top, then the full decode output."""
    pct = 100 * s["frames_ok"] / max(s["frames_expected"], 1)
    evm = f"{s['evm']:.1f} %" if s["evm"] is not None else "-"
    head = [
        f"satellite     : {s['satellite']}",
        f"pass start    : {s['pass_start']}",
        f"recording     : {s['file']}",
        f"frames        : {s['frames_ok']} of ~{s['frames_expected']} pass "
        f"Reed-Solomon ({pct:.0f} %)",
        f"EVM (median)  : {evm}   (the sample recording gives ~25 %; higher = noisier)",
        "channels      : " + (", ".join(f"{a} ({100*s['completeness'][a]:.0f} % received)"
                                        for a in s["channels"]) or "none"),
        f"products      : {', '.join(s['products']) or 'none'}",
        f"decode time   : {s['seconds']:.0f} s",
        "",
        "per chunk     : EVM %, frames ok / expected",
    ]
    head += [f"  chunk {k}: {i['evm']:5.1f} %, {i['ok']:4d} / {i['expected']}"
             for k, i in enumerate(infos)]
    with open(os.path.join(out_folder, "log.txt"), "w") as f:
        f.write("\n".join(head + ["", "-" * 60] + lines) + "\n")
