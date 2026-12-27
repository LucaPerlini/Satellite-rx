"""From channel images to nicer pictures: gap filling, RGB recipes, quicklook.

MSU-MR, the camera on Meteor-M2, has 6 channels. LRPT sends 3 of them at
a time, each as its own APID (stream of packets):

    APID  channel  wavelength     what it sees
     64     1      0.5-0.7 um     visible red: clouds, land, sea (daytime)
     65     2      0.7-1.1 um     near infrared: plants are bright here
     66     3      1.6-1.8 um     short-wave IR: ice clouds/snow look dark
     67     4      3.5-4.1 um     mid IR: fires, night fog
     68     5      10.5-11.5 um   thermal IR: temperature, works at night
     69     6      11.5-12.5 um   thermal IR

In the thermal channels the satellite sends WARM = BRIGHT, so cold cloud
tops look dark. Weather pictures usually flip that (cold clouds white),
so the recipes below use `inverted` thermal channels.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from meteor.image import MCU_PER_PACKET

PIECE_W = MCU_PER_PACKET * 8      # one packet = 8 rows x 112 pixels


# ---------------------------------------------------------------------------
# 1. Filling the gaps left by lost packets
# ---------------------------------------------------------------------------

def fill_gaps(img, received, max_lines=4, grey=96):
    """Fill the pieces of `img` that never arrived (they are black).

    received: (lines, 14) True/False from build_images, one per packet.
    Gaps of up to `max_lines` lines (8 pixel rows each) are filled by
    straight-line interpolation between the row just above and the row just
    below the gap, column by column: a smooth guess that looks continuous.
    Longer gaps would be invented data, so they are painted flat `grey`
    instead (clearly "no data", but less harsh than black).
    Short gaps at the top or bottom edge (nothing on one side) repeat the
    nearest good row; long ones stay black.
    Returns (filled image, number of pieces interpolated, number painted grey)."""
    out = img.astype(np.float32)
    n_lines, n_cols = received.shape
    n_interp = n_grey = 0
    for c in range(n_cols):
        cols = slice(c * PIECE_W, (c + 1) * PIECE_W)
        got = received[:, c]
        line = 0
        while line < n_lines:
            if got[line]:
                line += 1
                continue
            start = line                          # first missing line
            while line < n_lines and not got[line]:
                line += 1
            end = line                            # first line after the gap
            r0, r1 = start * 8, end * 8           # pixel rows to fill
            if start == 0 or end == n_lines:      # at the top/bottom edge:
                if start == 0 and end == n_lines:
                    continue                      # nothing at all in this column
                if end - start <= max_lines:      # short: repeat the nearest row
                    out[r0:r1, cols] = out[r1 if start == 0 else r0 - 1, cols]
                    n_interp += end - start
                continue                          # long: leave black
            if end - start <= max_lines:
                above = out[r0 - 1, cols]         # last good row above
                below = out[r1, cols]             # first good row below
                w = (np.arange(r0, r1) - (r0 - 1)) / (r1 - (r0 - 1))   # 0..1
                out[r0:r1, cols] = (1 - w)[:, None] * above + w[:, None] * below
                n_interp += end - start
            else:
                out[r0:r1, cols] = grey
                n_grey += end - start
    return out.astype(np.uint8), n_interp, n_grey


# ---------------------------------------------------------------------------
# 2. RGB recipes
# ---------------------------------------------------------------------------

def stretch(ch, low=0.5, high=99.5):
    """Contrast stretch: the darkest 0.5 % of pixels -> 0, the brightest
    0.5 % -> 1, linear in between. Pure black pixels (mostly 'no data')
    are left out when choosing the limits."""
    ch = ch.astype(np.float32)
    valid = ch[ch > 0]
    if valid.size == 0:
        return np.zeros_like(ch)
    lo, hi = np.percentile(valid, [low, high])
    return np.clip((ch - lo) / max(hi - lo, 1), 0, 1)


def inverted(ch):
    """Thermal channel flipped: cold = bright. (Very cold cloud tops can
    really be 0 in this channel, so here 0 is NOT treated as 'no data'.)"""
    return 1 - stretch(ch)


# Each recipe: which APIDs it needs, and how to build R, G, B (values 0..1).
# `c` is the dict {apid: image}. Add your own: it is just numpy.
RECIPES = {
    # The original false-colour composite, unchanged (no stretch).
    # red = green = near-IR (65), blue = visible (64)
    "composite": dict(
        needs=(64, 65),
        rgb=lambda c: (c[65] / 255, c[65] / 255, c[64] / 255),
        about="R=G=ch2 (65, near IR), B=ch1 (64, visible). Raw, no stretch."),

    # EUMETSAT 'Natural Colour': R = 1.6 um, G = 0.8 um, B = 0.6 um.
    # Vegetation green, bare soil brown, sea black, ice clouds/snow cyan.
    "natural": dict(
        needs=(64, 65, 66),
        rgb=lambda c: (stretch(c[66]), stretch(c[65]), stretch(c[64])),
        about="R=ch3 (66, 1.6 um), G=ch2 (65), B=ch1 (64). Needs channel 3, "
              "which the satellites send only on some days."),

    # Same idea without channel 3: vegetation green, sea dark blue-black,
    # clouds white, deserts pinkish.
    "vegetation": dict(
        needs=(64, 65),
        rgb=lambda c: (stretch(c[64]), stretch(c[65]), stretch(c[64])),
        about="R=ch1 (64), G=ch2 (65, plants bright), B=ch1 (64). Daytime."),

    # Day clouds: blue = inverted thermal, so cold high clouds are bright in
    # all three (white) while warm low clouds / fog miss blue (yellow).
    "day_clouds": dict(
        needs=(64, 65, 68),
        rgb=lambda c: (stretch(c[64]), stretch(c[65]), inverted(c[68])),
        about="R=ch1 (64), G=ch2 (65), B=inverted ch5 (68). High cold "
              "clouds white, low warm clouds yellow, plants green. Daytime."),

    # Thermal: inverted ch5 through a colour scale. Works day AND night.
    "thermal": dict(
        needs=(68,),
        rgb=lambda c: _colormap(inverted(c[68])),
        about="Inverted ch5 (68, 10.8 um) in colour: red/yellow = cold high "
              "cloud tops, blue = warm ground/sea. Day and night."),
}


def _colormap(v):
    rgba = plt.get_cmap("turbo")(v)     # 0..1 -> blue..green..yellow..red
    return rgba[..., 0], rgba[..., 1], rgba[..., 2]


def make_rgb(images, names):
    """Build the recipes in `names` that are possible with the channels we
    have. Returns {name: (H, W, 3) uint8}."""
    out = {}
    for name in names:
        r = RECIPES[name]
        if all(a in images for a in r["needs"]):
            R, G, B = r["rgb"](images)
            out[name] = np.rint(np.dstack([R, G, B]) * 255).clip(0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 3. Quicklook
# ---------------------------------------------------------------------------

def save_quicklook(img, path, width=800):
    """Small preview (800 px wide) of one picture, for skimming passes."""
    im = Image.fromarray(img)
    h = max(1, round(im.height * width / im.width))
    im.resize((width, h), Image.LANCZOS).convert("RGB").save(path, quality=85)
