"""Draw the plots and prepare the pictures of the README (docs/).

They need files that are too big for git:
  recordings/20261227_1420_METEOR-M2-4.wav   my own pass (OQPSK)
  output/20261227_1420_METEOR-M2-4/          its decoded pictures and log
  output/..._before_spike_fix/               the same, before the noise filters
  data/LRPT_16-29-02_137900kHz.wav           the sample recording (QPSK)

Run from the project folder:  python scripts/08_readme_figures.py
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from matplotlib.colors import LinearSegmentedColormap

from meteor import config
from meteor.io import load_iq_segment
from meteor.resample import resample_to_sps, matched_filter
from meteor.carrier import coarse_freq_offset, derotate
from meteor.timing import to_2sps
from meteor.tracking import evm
from meteor.fast import gardner_timing_fast, dd_carrier_tracking_fast
from meteor.oqpsk import oqpsk_symbols, limit_spikes, line_strength

OWN = os.path.join(config.RECORDINGS_DIR, "20261227_1420_METEOR-M2-4.wav")
DOCS = os.path.join(config.PROJECT_ROOT, "docs")
PASS = os.path.join(config.OUTPUT_DIR, "20261227_1420_METEOR-M2-4")
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
DENSITY = LinearSegmentedColormap.from_list("density", ["#ffffff", "#8dbcf0", BLUE, "#0b2f5c"])
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False})


def constellations(panels, fname):
    """One density plot per (title, symbols): darker = more symbols there."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.5))
    for ax, (title, s) in zip(axes, panels):
        s = s / np.sqrt(np.mean(np.abs(s) ** 2))
        ax.hist2d(s.real, s.imag, bins=110, range=[[-2, 2], [-2, 2]], cmap=DENSITY)
        ax.axhline(0, color="#dddddd", lw=0.8)
        ax.axvline(0, color="#dddddd", lw=0.8)
        ax.set(aspect="equal", xlabel="I", ylabel="Q", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_title(title, fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(DOCS, fname), dpi=150)
    plt.close(fig)


def qpsk_stages(iq, fs):
    """The QPSK chain of pipeline.decode_chunk, keeping every stage."""
    iq, fs = resample_to_sps(iq, fs, config.SYMBOL_RATE, config.OUT_SPS)
    iq = matched_filter(iq, config.OUT_SPS, beta=0.6, span=16)
    filtered = iq[::config.OUT_SPS]                     # one sample per symbol, no sync
    iq = derotate(iq, fs, coarse_freq_offset(iq, fs))
    timed = gardner_timing_fast(to_2sps(iq, config.OUT_SPS), mu_gain=0.01)
    tracked = dd_carrier_tracking_fast(timed, alpha=0.01, beta=0.00005)
    return filtered, timed, tracked


# 1. sample recording: the three stages of the QPSK receiver
fs, iq = load_iq_segment(config.IQ_PATH, 40, 10)
filtered, timed, tracked = [s[-200_000:] for s in qpsk_stages(iq, fs)]
print(f"sample, 40-50 s: EVM {evm(tracked):.1f} %")
constellations([("After the matched filter", filtered),
                ("After Gardner timing recovery", timed),
                (f"After the carrier loop (EVM {evm(tracked):.0f} %)", tracked)],
               "constellation_qpsk_sample.png")

# 2. my pass: the same recording read by the QPSK and by the OQPSK receiver
fs, iq = load_iq_segment(OWN, 430, 30)
as_qpsk = qpsk_stages(limit_spikes(iq), fs)[2][-500_000:]
symbols, f_off = oqpsk_symbols(iq, fs, 72000)
as_oqpsk = symbols[-500_000:]
print(f"own pass, 430-460 s: QPSK chain EVM {evm(as_qpsk):.1f} %, "
      f"OQPSK chain EVM {evm(as_oqpsk):.1f} %, offset {f_off:.0f} Hz")
constellations([("Read as QPSK:\nI and Q at the same moment", as_qpsk),
                (f"Read as OQPSK: Q half a symbol\nlater (EVM {evm(as_oqpsk):.0f} %)", as_oqpsk)],
               "constellation_oqpsk_own_pass.png")

# 3. my pass: the two lines that appear when OQPSK is squared
piece = limit_spikes(iq)[:1 << 17]
S = np.abs(np.fft.fftshift(np.fft.fft(piece ** 2))) ** 2
S = 10 * np.log10(S / np.median(S))
f = np.fft.fftshift(np.fft.fftfreq(len(piece), 1 / fs))
offsets, db = line_strength(piece, fs, 72000, len(piece))
carrier = offsets[db.argmax()]
print(f"own pass, two lines: carrier {carrier:.0f} Hz, {db.max():.1f} dB")
fig, ax = plt.subplots(figsize=(9, 3.8))
group = 16                                              # highest of 16 bins, to draw less
ax.plot(f[::group] / 1e3, S.reshape(-1, group).max(axis=1), color=BLUE, lw=0.9)
ax.set(xlim=(-93.75, 93.75), ylim=(0, 30), xlabel="Frequency in the squared signal (kHz)",
       ylabel="Level above the median (dB)")
for side, name in ((-1, "2f \u2212 symbol rate"), (1, "2f + symbol rate")):
    x = (2 * carrier + side * 72000) / 1e3
    near = np.abs(f / 1e3 - x) < 0.1
    ax.annotate(f"{name}\n{x:+.1f} kHz", (x, S[near].max()), xytext=(0, 6),
                textcoords="offset points", ha="center", color=INK)
fig.tight_layout()
fig.savefig(os.path.join(DOCS, "oqpsk_two_lines.png"), dpi=150)
plt.close(fig)

# 4. my pass: good frames per minute, before and after the noise filters
def frames_per_chunk(folder):
    """The "chunk 5:  42.9 %,  450 / 553" lines of a log.txt."""
    text = open(os.path.join(folder, "log.txt")).read()
    return [int(n) for n in re.findall(r"^  chunk \d+: .*?(\d+) / \d+$", text, re.M)]

before, after = frames_per_chunk(PASS + "_before_spike_fix"), frames_per_chunk(PASS)
print(f"own pass, good frames: {sum(before)} before, {sum(after)} after")
x = np.arange(len(after))
fig, ax = plt.subplots(figsize=(9, 3.6))
for shift, values, color, name in ((-0.21, before, ORANGE, "before"), (0.21, after, BLUE, "after")):
    ax.bar(x + shift, values, 0.38, color=color, label=f"{name}: {sum(values)} good frames")
    for k, v in enumerate(values):
        if v:
            ax.text(k + shift, v + 8, str(v), ha="center", fontsize=9, color=INK)
ax.axhline(553, color="#aaaaaa", lw=1, ls="--", zorder=0)
ax.text(15.5, 560, "all frames sent", ha="right", color=GREY, fontsize=9.5)
ax.set(xticks=x, xlabel="Minute of the recording", ylabel="Frames passing Reed-Solomon", ylim=(0, 620))
ax.legend(frameon=False, loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(DOCS, "frames_before_after.png"), dpi=150)

# 5. my pass: two pictures, turned north up (the satellite was flying north)
def picture(name):
    return Image.open(os.path.join(PASS, name)).convert("RGB").rotate(180)

picture("vegetation.png").save(os.path.join(DOCS, "own_pass_vegetation.jpg"), quality=88)
infrared = ImageOps.autocontrast(picture("channel_67.png").convert("L"), cutoff=0.5)
infrared.save(os.path.join(DOCS, "own_pass_infrared.jpg"), quality=88)
