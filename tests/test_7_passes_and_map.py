"""Pass prediction, the time of each row, and the position of each pixel.
Uses a fixed orbit, so no internet is needed."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from skyfield.api import EarthSatellite, wgs84

from meteor import config, passes
from meteor.georef import pixel_lonlat, row_times

# a real M2 4 style orbit (820 km, 98.7 degrees), from 1 January 2026
LINE_1 = "1 59051U 24039A   26001.50000000  .00000000  00000-0  00000-0 0  9990"
LINE_2 = "2 59051  98.7000  10.0000 0007000  90.0000 270.0000 14.22390000 10007"


@pytest.fixture
def orbit(monkeypatch):
    orbit = EarthSatellite(LINE_1, LINE_2, "TEST", passes.ts)
    monkeypatch.setattr(passes, "load_tle", lambda sat, update=True: orbit)
    monkeypatch.setattr(passes, "enabled_satellites", lambda: [config.SATELLITES[1]])
    return orbit


START = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


def elevation(orbit, when):
    t = passes.ts.from_datetime(when)
    return (orbit - passes.station()).at(t).altaz()[0].degrees


def test_passes_rise_and_set_at_the_horizon(orbit):
    found = passes.find_passes(24, start=START)
    assert 3 <= len(found) <= 8
    for p in found:
        assert p["aos"] < p["tca"] < p["los"]
        assert abs(elevation(orbit, p["aos"])) < 0.1
        assert abs(elevation(orbit, p["los"])) < 0.1
        assert p["max_elev"] >= config.MIN_MAX_ELEVATION


def test_pass_in_progress_is_kept(orbit):
    p = max(passes.find_passes(24, start=START), key=lambda p: p["max_elev"])
    now = p["tca"] + timedelta(seconds=30)                   # just after the top
    again = passes.find_passes(1, start=now)
    assert again[0]["los"] == pytest.approx(p["los"], abs=timedelta(seconds=1))
    assert abs(again[0]["aos"] - now) < timedelta(seconds=1)


def test_row_times_use_the_satellite_clock():
    start = datetime(2026, 12, 27, 13, 20, tzinfo=timezone.utc)
    noon = 13 * 3600_000 + 20 * 60_000
    packets = [dict(apid=64, ms=noon + k * 1231) for k in range(10)]
    assert row_times(packets, 80, start)[0] == start
    moscow = [dict(p, ms=p["ms"] + 3 * 3600_000) for p in packets]
    assert row_times(moscow, 80, start, clock_h=3)[0] == start


def test_middle_pixel_is_right_below_the_satellite(orbit):
    times = [START + timedelta(seconds=k) for k in range(4)]
    lon, lat = pixel_lonlat(orbit, times)
    below = wgs84.subpoint_of(orbit.at(passes.ts.from_datetimes(times)))
    assert lon.shape == (4, 1568)
    middle_lat = lat[:, 783:785].mean(axis=1)
    middle_lon = lon[:, 783:785].mean(axis=1)
    # (0.2 degrees: georef.py uses a round Earth, which shifts the latitude)
    assert np.allclose(middle_lat, below.latitude.degrees, atol=0.2)
    assert np.allclose(middle_lon, below.longitude.degrees, atol=0.1)
