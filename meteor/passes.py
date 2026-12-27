"""When does a satellite fly over us?

1. Download its TLE: two lines of numbers that describe the orbit.
   They slowly go out of date, so we download fresh ones when our copy in
   data/tle/ is older than config.TLE_MAX_AGE_H (12 h), and use the copy
   when there is no internet.
2. skyfield turns TLE + our location (config.py) into rise / highest
   point / set times.
"""
import os
import time
import urllib.request
from datetime import datetime, timezone

from skyfield.api import load, wgs84, EarthSatellite

from meteor.config import (STATION_LAT, STATION_LON, STATION_ELEV_M,
                           SATELLITES, MIN_MAX_ELEVATION, HORIZON_DEG, TLE_DIR,
                           TLE_MAX_AGE_H)

# Two places that publish TLEs. If the first fails we try the second.
TLE_URLS = [
    "https://celestrak.org/NORAD/elements/gp.php?CATNR={id}&FORMAT=tle",
    "https://db.satnogs.org/api/tle/?norad_cat_id={id}&format=json",
]

ts = load.timescale()     # skyfield's clock (knows about leap seconds etc.)


def enabled_satellites():
    return [s for s in SATELLITES if s["enabled"]]


def _download_tle(norad_id):
    """Return the 2 TLE lines as text, or None if every source failed."""
    import json
    for url in TLE_URLS:
        try:
            with urllib.request.urlopen(url.format(id=norad_id), timeout=15) as r:
                text = r.read().decode()
            if text.lstrip().startswith("["):              # SatNOGS answers in JSON
                d = json.loads(text)[0]
                text = d["tle1"] + "\n" + d["tle2"]
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            l1 = [l for l in lines if l.startswith("1 ")][0]
            l2 = [l for l in lines if l.startswith("2 ")][0]
            return l1 + "\n" + l2 + "\n"
        except Exception as e:
            print(f"  (could not get TLE from {url.split('/')[2]}: {e})")
    return None


def load_tle(sat, update=True):
    """Get the satellite's orbit as a skyfield EarthSatellite.
    The TLE is kept in data/tle/<norad id>.tle. It is downloaded again only
    when that copy is older than config.TLE_MAX_AGE_H hours (or missing);
    update=False never downloads. If the download fails, the old copy is
    used (fine for a few days, see the warning below)."""
    os.makedirs(TLE_DIR, exist_ok=True)
    path = os.path.join(TLE_DIR, f"{sat['norad_id']}.tle")
    age_h = (time.time() - os.path.getmtime(path)) / 3600 if os.path.exists(path) else 1e9
    if update and age_h > TLE_MAX_AGE_H:
        text = _download_tle(sat["norad_id"])
        if text:
            with open(path, "w") as f:
                f.write(text)
    if not os.path.exists(path):
        raise RuntimeError(f"No TLE for {sat['name']}: no internet and no saved copy.")
    l1, l2 = open(path).read().split("\n")[:2]
    orbit = EarthSatellite(l1, l2, sat["name"], ts)
    age_days = (datetime.now(timezone.utc) - orbit.epoch.utc_datetime()).days
    if age_days > 7:
        print(f"  WARNING: TLE for {sat['name']} is {age_days} days old, "
              f"pass times may be off by a minute or more.")
    return orbit


def station():
    """Our ground station as a skyfield position (from config.py)."""
    return wgs84.latlon(STATION_LAT, STATION_LON, elevation_m=STATION_ELEV_M)


def find_passes(hours=24, update_tle=True, start=None):
    """All passes of the enabled satellites in the next `hours`.
    Returns a list of dicts sorted by start time:
        sat (the profile from config.py), aos (rise), tca (highest point),
        los (set) as UTC datetimes, max_elev in degrees.
    A pass that is already in progress is included, with aos = now."""
    here = station()
    t0 = ts.from_datetime(start or datetime.now(timezone.utc))
    t1 = ts.tt_jd(t0.tt + hours / 24)
    passes = []
    for sat in enabled_satellites():
        orbit = load_tle(sat, update_tle)
        times, events = orbit.find_events(here, t0, t1, altitude_degrees=HORIZON_DEG)
        # events: 0 = rises, 1 = highest point, 2 = sets.
        # Walk through them and group each rise..set into one pass.
        current = dict(aos=t0, tca=None)          # aos = now, if already in progress
        for t, ev in zip(times, events):
            if ev == 0:                                  # rises
                current = dict(aos=t, tca=None)
            elif ev == 1:                                # highest point
                current["tca"] = t
            elif ev == 2:                                # sets: pass complete
                if current["tca"] is None:               # we start after the highest
                    current["tca"] = current["aos"]      # point: now is the highest left
                alt = (orbit - here).at(current["tca"]).altaz()[0]
                if alt.degrees >= MIN_MAX_ELEVATION:
                    passes.append(dict(sat=sat,
                                       aos=current["aos"].utc_datetime(),
                                       tca=current["tca"].utc_datetime(),
                                       los=t.utc_datetime(),
                                       max_elev=alt.degrees))
    return sorted(passes, key=lambda p: p["aos"])
