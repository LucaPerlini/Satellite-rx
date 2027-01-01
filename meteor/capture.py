"""Record IQ from the RTL-SDR into a .wav file your decoder can read.

How it works:
  rtl_sdr (the command-line program of the rtl-sdr package) tunes the
  dongle and prints raw samples to its output, which we read here:

    rtl_sdr  --1.5 MS/s, 8-bit-->  this file:  low-pass + keep 1 of 8
                                              --187.5 kHz, 16-bit-->  stereo .wav

  The raw format of rtl_sdr: bytes I,Q,I,Q,... each from 0 to 255
  (127.5 = zero). We turn them into complex numbers, filter away
  everything outside the ~120 kHz Meteor signal, then decimate by 8.
  The result is the same format as your sample recording
  (stereo wav, left = I, right = Q, 187500 Hz), so load_iq reads it.
"""
import os
import shutil
import subprocess
import time
import wave
import numpy as np
from scipy.signal import firwin, lfilter

from meteor.config import (SDR_SAMPLE_RATE, DECIMATION, WAV_SAMPLE_RATE,
                           SDR_PPM)

BLOCK = SDR_SAMPLE_RATE // 10       # samples handled at a time (0.1 s);
                                    # a multiple of DECIMATION, see below


def rtl_sdr_command(freq_hz, n_samples, gain):
    """The rtl_sdr command line. You can paste it in a terminal to test it
    (replace the final '-' with a file name)."""
    cmd = ["rtl_sdr",
           "-f", str(int(freq_hz)),          # centre frequency (Hz)
           "-s", str(SDR_SAMPLE_RATE),       # sample rate
           "-n", str(int(n_samples))]        # stop after this many samples
    if gain:                                 # no -g = the dongle's automatic gain
        cmd += ["-g", str(gain)]
    if SDR_PPM:
        cmd += ["-p", str(SDR_PPM)]
    return cmd + ["-"]                       # "-" = write samples to stdout


def record_wav(path, freq_hz, seconds, gain):
    """Record `seconds` of IQ at freq_hz into the stereo .wav `path`.
    gain: tuner gain in dB (0 = automatic), see gain.py."""
    if shutil.which("rtl_sdr") is None:
        raise RuntimeError("rtl_sdr not found. Install it: sudo apt install rtl-sdr")

    # Low-pass filter: keep +-80 kHz (the signal is ~+-60 kHz, plus Doppler),
    # remove the rest, so nothing folds back in when we keep only 1 of 8.
    taps = firwin(127, 80_000, fs=SDR_SAMPLE_RATE)
    state = np.zeros(len(taps) - 1, complex)   # filter memory between blocks

    n_total = int(seconds * SDR_SAMPLE_RATE)
    cmd = rtl_sdr_command(freq_hz, n_total, gain)
    print("  running:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    out = wave.open(path, "wb")
    out.setnchannels(2)                      # left = I, right = Q
    out.setsampwidth(2)                      # 16-bit
    out.setframerate(WAV_SAMPLE_RATE)

    n_done = 0
    t_start = time.time()
    try:
        while True:
            raw = proc.stdout.read(2 * BLOCK)        # 2 bytes (I and Q) per sample
            if len(raw) < 2:
                break                                # rtl_sdr finished (or failed)
            raw = raw[:len(raw) // 2 * 2]
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 127.5) / 127.5
            iq = x[0::2] + 1j * x[1::2]              # even bytes = I, odd = Q
            # filter (keeping the memory `state` so blocks join smoothly),
            # then keep every 8th sample. BLOCK is a multiple of 8, so the
            # "every 8th" stays in step from one block to the next.
            y, state = lfilter(taps, 1.0, iq, zi=state)
            y = y[::DECIMATION]
            # to 16-bit integers, interleaved I,Q,I,Q (how a stereo wav is stored)
            pcm = np.empty(2 * len(y), np.int16)
            pcm[0::2] = np.clip(y.real * 20000, -32767, 32767)
            pcm[1::2] = np.clip(y.imag * 20000, -32767, 32767)
            out.writeframes(pcm.tobytes())

            n_done += len(iq)
            if n_done % (SDR_SAMPLE_RATE * 30) < BLOCK:  # progress every ~30 s
                print(f"  recorded {n_done / SDR_SAMPLE_RATE:5.0f} of {seconds:.0f} s")
    except BaseException:                            # disk full, Ctrl+C...
        proc.stdout.close()                          # rtl_sdr would wait forever
        proc.terminate()                             # for us to read: stop it
        raise
    finally:
        proc.wait()
        out.close()

    got_s = n_done / SDR_SAMPLE_RATE
    if got_s < 1:
        os.remove(path)                          # don't keep an empty recording
        raise RuntimeError("rtl_sdr gave no samples. Is the dongle plugged in? "
                           "(try: rtl_test)")
    if got_s < 0.95 * seconds:
        print(f"  WARNING: only {got_s:.0f} of {seconds:.0f} s recorded")
    print(f"  saved {path} ({got_s:.0f} s, took {time.time() - t_start:.0f} s)")
    return path
