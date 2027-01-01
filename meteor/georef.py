"""Georeferencing: where on Earth is each pixel? Then draw it on a map.

What we know:
  * every image line carries a time stamp (packet "ms"),
  * the TLE tells where the satellite was at that time, and where it was
    going (skyfield computes it),
  * the camera (MSU-MR) scans a mirror across the ground track, from one
    side to the other: pixel column 0 looks SCAN_HALF_ANGLE degrees to the
    right of the flight direction, column 1567 the same to the left, and
    the middle column straight down.

So for every pixel: start at the satellite, look down, tilt the look
direction sideways by the scan angle, and see where that ray hits the
Earth. That gives (latitude, longitude) for every pixel.

With that we make two kinds of picture, and keep the original too:
  <name>_overlay.png  the ORIGINAL strip, untouched geometry, with
                      coastlines and borders drawn on top
  map_<name>.png      the picture re-drawn onto a latitude/longitude map
                      (north up, straight grid lines), with coastlines
"""
import os
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw

from meteor import config
from meteor.image import line_period

R_EARTH = 6371.0                   # km (a sphere is good enough here)
SCAN_HALF_ANGLE = 53.5             # degrees, nadir to the image edge (fitted to
                                   # the coastlines of the sample recording)
WIDTH = 1568                       # pixels per image line
MAX_MAP_PIXELS = 8e6               # bigger maps are drawn coarser (speed)
MAPS = os.path.join(os.path.dirname(__file__), "maps", "natural_earth_50m.npz")


# ---------------------------------------------------------------------------
# 1. time of every image row
# ---------------------------------------------------------------------------

def row_times(packets, n_rows, pass_start, clock_h=0):
    """UTC datetime of every pixel row.
    build_images puts a line (8 rows) every `line_ms` from the first time
    stamp, so we do the same: row r is at t_first + r * line_ms / 8.
    The packets only know the time of day, the date comes from pass_start.
    clock_h: hours the satellite's clock is ahead of UTC (config.SATELLITES)."""
    ms = np.unique([p["ms"] for p in packets if 64 <= p["apid"] <= 69])
    line_ms = line_period(ms)
    t_first = ms[0] + config.GEOREF_TIME_OFFSET_S * 1000
    # date: the day (yesterday/today/tomorrow) that puts the pass closest to
    # pass_start, which also handles passes around midnight
    day = datetime(pass_start.year, pass_start.month, pass_start.day, tzinfo=timezone.utc)
    cands = [day + timedelta(days=d, milliseconds=float(t_first),
                              hours=-clock_h) for d in (-1, 0, 1)]
    t0 = min(cands, key=lambda t: abs((t - pass_start).total_seconds()))
    return [t0 + timedelta(milliseconds=float(r * line_ms / 8)) for r in range(n_rows)]


# ---------------------------------------------------------------------------
# 2. latitude / longitude of every pixel
# ---------------------------------------------------------------------------

def pixel_lonlat(orbit, times, col_step=8):
    """Longitude and latitude (degrees) of every pixel, shape (rows, 1568).
    Computed exactly every `col_step` columns and interpolated in between
    (the result changes slowly along a row)."""
    from skyfield.api import load
    from skyfield.framelib import itrs
    ts = load.timescale()
    t = ts.from_datetimes(times)
    # satellite position and velocity in the Earth-fixed frame (km, km/s)
    pos, vel = orbit.at(t).frame_xyz_and_velocity(itrs)
    P = pos.km.T                                     # (rows, 3)
    V = vel.km_per_s.T
    up = P / np.linalg.norm(P, axis=1, keepdims=True)
    right = np.cross(V, up)                          # right of the flight direction
    right /= np.linalg.norm(right, axis=1, keepdims=True)

    cols = np.arange(0, WIDTH + col_step, col_step).clip(0, WIDTH - 1)
    # column 0 looks right, the middle column down, the last column left
    theta = np.radians(SCAN_HALF_ANGLE) * (1 - 2 * cols / (WIDTH - 1))
    # look direction for every (row, sampled column): down tilted sideways
    d = (np.cos(theta)[None, :, None] * -up[:, None, :] +
         np.sin(theta)[None, :, None] * right[:, None, :])
    # where does the ray P + s*d hit the sphere |X| = R_EARTH ?
    # |P + s d|^2 = R^2  ->  s^2 + 2 s (P.d) + |P|^2 - R^2 = 0 (|d| = 1)
    pd = np.einsum("rk,rck->rc", P, d)
    pp = np.einsum("rk,rk->r", P, P)[:, None]
    s = -pd - np.sqrt(np.maximum(pd ** 2 - (pp - R_EARTH ** 2), 0))
    X = P[:, None, :] + s[..., None] * d
    lon = np.degrees(np.arctan2(X[..., 1], X[..., 0]))
    lat = np.degrees(np.arcsin(X[..., 2] / np.linalg.norm(X, axis=2)))
    # interpolate the skipped columns (via unit vectors, safe at +-180 deg)
    full = np.arange(WIDTH)
    xyz = [np.array([np.interp(full, cols, row) for row in comp])
           for comp in (np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                        np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                        np.sin(np.radians(lat)))]
    lon = np.degrees(np.arctan2(xyz[1], xyz[0]))
    lat = np.degrees(np.arctan2(xyz[2], np.hypot(xyz[0], xyz[1])))
    return lon, lat


# ---------------------------------------------------------------------------
# 3. drawing
# ---------------------------------------------------------------------------

def load_lines():
    """Coastlines (+ lakes) and country borders from Natural Earth (public
    domain, 1:50 million). Each is an (N, 2) array of lon, lat; NaN rows
    separate the separate lines."""
    d = np.load(MAPS)
    return d["coast"], d["borders"]


def _draw_lines(draw, xy_func, lines, color, width=1):
    """Draw polylines; xy_func turns (lon, lat) arrays into pixel x, y
    (NaN = not on the picture)."""
    x, y = xy_func(lines[:, 0], lines[:, 1])
    breaks = np.isnan(x) | np.isnan(y)
    seg = []
    for xi, yi, b in zip(x, y, breaks):
        if b:
            if len(seg) > 1:
                draw.line(seg, fill=color, width=width)
            seg = []
        else:
            seg.append((float(xi), float(yi)))
    if len(seg) > 1:
        draw.line(seg, fill=color, width=width)


def _to_rgb(img):
    return Image.fromarray(img).convert("RGB")


def overlay_on_strip(img, lon, lat, coast, borders):
    """The original picture with coastlines/borders drawn on top.
    To know where a (lon, lat) point falls in the strip we look up the
    nearest pixel in a KD-tree (a fast 'nearest point' search)."""
    step = 4                                          # use every 4th pixel
    sub_lon, sub_lat = lon[::step, ::step], lat[::step, ::step]
    rows, cols = np.mgrid[0:lon.shape[0]:step, 0:WIDTH:step]
    tree = cKDTree(_unit(sub_lon.ravel(), sub_lat.ravel()))
    max_d = 3 * step * 1.1 / R_EARTH                  # ~13 km: else off the picture

    def xy(lo, la):
        ok = ~np.isnan(lo)
        x = np.full(lo.shape, np.nan)
        y = np.full(lo.shape, np.nan)
        # only points inside the picture's lon/lat box are looked up
        box = ok & (lo > np.nanmin(sub_lon) - 1) & (lo < np.nanmax(sub_lon) + 1) & \
            (la > np.nanmin(sub_lat) - 1) & (la < np.nanmax(sub_lat) + 1)
        dist, i = tree.query(_unit(lo[box], la[box]))
        inside = dist < max_d
        idx = np.where(box)[0][inside]
        x[idx] = cols.ravel()[i[inside]]
        y[idx] = rows.ravel()[i[inside]]
        return x, y

    im = _to_rgb(img)
    draw = ImageDraw.Draw(im)
    _draw_lines(draw, xy, borders, (255, 64, 64))
    _draw_lines(draw, xy, coast, (255, 230, 0))
    return im


def reproject(img, lon, lat, coast, borders, deg_per_px=0.0125):
    """Re-draw the picture on a plain latitude/longitude grid (north up),
    with coastlines, borders and a 5-degree grid.
    For every map pixel we find where it is in the strip (KD-tree again,
    4 nearest points, weighted), then read the picture there."""
    step = 2
    sub_lon, sub_lat = lon[::step, ::step], lat[::step, ::step]
    rows, cols = np.mgrid[0:lon.shape[0]:step, 0:WIDTH:step]
    tree = cKDTree(_unit(sub_lon.ravel(), sub_lat.ravel()))

    if np.max(lon) - np.min(lon) > 180:                 # strip crosses the 180 deg
        lon = lon % 360                                 # line: use 0..360 instead
        coast = coast.copy(); coast[:, 0] %= 360        # (lines that wrap get a
        borders = borders.copy(); borders[:, 0] %= 360  #  stray stroke, rare)
    lat_mid = np.radians(np.mean(lat))
    dlon = deg_per_px / max(np.cos(lat_mid), 0.2)      # square-ish pixels
    lon0, lon1 = np.min(lon), np.max(lon)
    lat0, lat1 = np.min(lat), np.max(lat)
    W = int((lon1 - lon0) / dlon) + 1
    H = int((lat1 - lat0) / deg_per_px) + 1
    if W * H > MAX_MAP_PIXELS:                          # keep it reasonable
        f = np.sqrt(W * H / MAX_MAP_PIXELS)
        deg_per_px *= f; dlon *= f
        W, H = int((lon1 - lon0) / dlon) + 1, int((lat1 - lat0) / deg_per_px) + 1
    glon, glat = np.meshgrid(lon0 + np.arange(W) * dlon, lat1 - np.arange(H) * deg_per_px)
    dist, i = tree.query(_unit(glon.ravel(), glat.ravel()), k=4)
    w = 1 / np.maximum(dist, 1e-9)
    r = (rows.ravel()[i] * w).sum(1) / w.sum(1)
    c = (cols.ravel()[i] * w).sum(1) / w.sum(1)
    inside = dist[:, 0] < 2 * step * 1.5 / R_EARTH       # ~ 3 km

    chans = img[..., None] if img.ndim == 2 else img[..., :3]
    out = np.zeros((H * W, chans.shape[2]), np.uint8)
    for k in range(chans.shape[2]):
        out[:, k] = map_coordinates(chans[..., k], [r, c], order=1)
    out[~inside] = 0
    out = out.reshape(H, W, -1).squeeze()

    def xy(lo, la):
        return (lo - lon0) / dlon, (lat1 - la) / deg_per_px

    im = _to_rgb(out)
    draw = ImageDraw.Draw(im)
    grid = []
    for g in np.arange(np.ceil(lon0 / 5) * 5, lon1, 5):          # meridians
        grid += [[g, lat0], [g, lat1], [np.nan, np.nan]]
    for g in np.arange(np.ceil(lat0 / 5) * 5, lat1, 5):          # parallels
        grid += [[lon0, g], [lon1, g], [np.nan, np.nan]]
    _draw_lines(draw, xy, np.array(grid, float), (128, 128, 128))
    _draw_lines(draw, xy, borders.astype(float), (255, 64, 64))
    _draw_lines(draw, xy, coast.astype(float), (255, 230, 0))
    return im


def _unit(lon, lat):
    """lon/lat (deg) -> points on the unit sphere, so distances are right
    everywhere (also across the 180 deg line)."""
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


# ---------------------------------------------------------------------------
# 4. called by pipeline.decode_file
# ---------------------------------------------------------------------------

def make_maps(images, rgbs, packets, sat, pass_start, out_folder, log=print,
              time_known=True):
    """Make <name>_overlay.png and map_<name>.png for the pictures listed in
    config.MAP_PRODUCTS. Returns the saved file names.
    time_known=False: pass_start is only a date (decode --date), so don't
    check that the image time matches it."""
    from meteor.passes import load_tle
    if pass_start is None:
        raise ValueError("date of the pass unknown (use --date with decode)")
    orbit = load_tle(sat)
    age = abs((orbit.epoch.utc_datetime() - pass_start).days)
    if age > 14:
        log(f"  WARNING: the TLE is {age} days away from the pass: "
            f"the map can be off by tens of km")
    n_rows = next(iter(images.values())).shape[0]
    times = row_times(packets, n_rows, pass_start, sat.get("clock_h", 0))
    gap_min = abs((times[0] - pass_start).total_seconds()) / 60
    if time_known and gap_min > 30:
        raise ValueError(f"the image time stamps ({times[0]:%H:%M} UTC) are {gap_min:.0f} min "
                         f"from the recording time ({pass_start:%H:%M} UTC): wrong satellite "
                         f"or date? (with decode, give the right --sat / --date)")
    log(f"  map: {sat['name']}, image from {times[0]:%Y-%m-%d %H:%M:%S} "
        f"to {times[-1]:%H:%M:%S} UTC")
    lon, lat = pixel_lonlat(orbit, times)
    coast, borders = load_lines()
    pictures = dict(rgbs)
    pictures.update({f"channel_{a}": img for a, img in images.items()})
    saved = []
    for name in config.MAP_PRODUCTS:
        if name not in pictures:
            continue
        for kind, im in (("overlay", overlay_on_strip(pictures[name], lon, lat, coast, borders)),
                         ("map", reproject(pictures[name], lon, lat, coast, borders))):
            fname = os.path.join(out_folder, f"{name}_overlay.png" if kind == "overlay"
                                 else f"map_{name}.png")
            im.save(fname)
            log(f"saved {fname}")
            saved.append(fname)
    return saved
