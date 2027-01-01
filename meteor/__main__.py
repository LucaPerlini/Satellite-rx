"""Command line of the receiver. Run from the project folder:

    python -m meteor decode data/LRPT_16-29-02_137900kHz.wav   # decode a recording
    python -m meteor passes                                    # list next passes
    python -m meteor auto                                      # wait, record, decode (loop)
    python -m meteor record --at 18:42 --minutes 12            # manual recording
    python -m meteor check recordings/x.wav                    # is there a signal?
    python -m meteor gain                                      # test the gain tuning

Add -h to any command for its options, e.g.  python -m meteor auto -h
"""
import argparse
import os
import re
import time
from datetime import datetime, timedelta, timezone

from meteor import config


def local(dt):
    """UTC datetime -> your computer's local time, as 'Tue 09 Dec 18:42:10'."""
    return dt.astimezone().strftime("%a %d %b %H:%M:%S")


def find_satellite(name):
    """Profile from config.SATELLITES by (part of) its name, e.g. '4' or 'M2 3'."""
    sats = [s for s in config.SATELLITES if name.lower() in s["name"].lower()]
    if len(sats) != 1:
        names = ", ".join(s["name"] for s in config.SATELLITES)
        raise SystemExit(f"Satellite '{name}' not found (or not unique). Known: {names}")
    return sats[0]


def satellite_of(args):
    """The satellite given with --sat, or read from a file name made by
    `auto`/`record` (20261227_1420_METEOR-M2-4.wav). None if unknown."""
    if args.sat:
        return find_satellite(args.sat)
    for s in config.SATELLITES:
        if s["name"].replace(" ", "-") in os.path.basename(args.wav):
            return s
    return None


def wait_until(when, what):
    """Sleep until the UTC datetime `when`, printing a countdown now and then."""
    while True:
        left = (when - datetime.now(timezone.utc)).total_seconds()
        if left <= 0:
            return
        if left > 60:
            print(f"  {what} in {left/60:.0f} min ({local(when)})")
        time.sleep(min(left, 600 if left > 1200 else 60))   # Ctrl+C to stop


def record_and_decode(sat, seconds, decode=True, gain=None, force=False):
    """Record `seconds` at the satellite's frequency, check that there is a
    signal, decode, and notify. gain=None: choose it now (gain.py)."""
    from meteor.capture import record_wav
    from meteor.gain import choose_gain
    from meteor.detect import signal_strength
    from meteor.pipeline import decode_file
    from meteor.notify import notify, pass_summary
    if gain is None:
        gain = choose_gain(sat["freq_hz"])
    os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    sat_tag = sat["name"].replace(" ", "-")
    path = os.path.join(config.RECORDINGS_DIR, f"{stamp}_{sat_tag}.wav")
    start = datetime.now(timezone.utc)
    print(f"Recording {sat['name']} at {sat['freq_hz']/1e6:.4f} MHz for "
          f"{seconds/60:.1f} min, gain {gain} dB")
    record_wav(path, sat["freq_hz"], seconds, gain)
    if not decode:
        notify("Pass recorded", f"{sat['name']} -> {path}")
        return
    # quick check before spending minutes on decoding (detect.py)
    db, _ = signal_strength(path, sat=sat)
    print(f"Signal check: {db:.1f} dB (need {config.SIGNAL_MIN_DB} dB)")
    if db < config.SIGNAL_MIN_DB and not force:
        print("No Meteor signal in this recording, not decoding. "
              f"(decode it anyway: python -m meteor decode {path} --sat '{sat['name']}')")
        notify("Pass: no signal", f"{sat['name']}, {db:.0f} dB. Recording kept: {path}")
        return
    summary = decode_file(path, sat=sat, pass_start=start)
    notify("Pass decoded", pass_summary(summary))


# --- the commands ----------------------------------------------------------

def cmd_decode(args):
    from meteor.pipeline import decode_file
    from meteor.products import RECIPES
    sat = satellite_of(args)
    if sat and args.modulation:
        # qpsk = the old Meteor-M2, whose clock runs on Moscow time
        sat = dict(sat, modulation=args.modulation,
                   clock_h=3 if args.modulation == "qpsk" else 0)
    pass_start = None
    if args.date:                       # "2026-12-09" or "2026-12-09 20:50" (UTC)
        fmt = "%Y-%m-%d %H:%M" if " " in args.date else "%Y-%m-%d"
        pass_start = datetime.strptime(args.date, fmt).replace(tzinfo=timezone.utc)
        if " " not in args.date:
            pass_start += timedelta(hours=12)
    else:                               # from a file name like 20261209_2050_...
        m = re.match(r"(\d{8}_\d{4})", os.path.basename(args.wav))
        if m:
            pass_start = datetime.strptime(m.group(1), "%Y%m%d_%H%M").astimezone(timezone.utc)
    recipes = args.rgb.split(",") if args.rgb else None
    for name in recipes or []:          # a typo must not show up after the decode
        if name not in RECIPES:
            raise SystemExit(f"No RGB recipe '{name}'. Known: {', '.join(RECIPES)}")
    if args.time_offset is not None:
        config.GEOREF_TIME_OFFSET_S = args.time_offset
    decode_file(args.wav, sat=sat, start_s=args.start, duration_s=args.duration,
                pass_start=pass_start, recipes=recipes,
                time_known=not (args.date and " " not in args.date),
                modulation=args.modulation)


def cmd_gain(args):
    from meteor.gain import tune_gain
    tune_gain(find_satellite(args.sat)["freq_hz"])


def cmd_check(args):
    from meteor.detect import signal_strength
    sat = satellite_of(args)
    db, pieces = signal_strength(args.wav, sat=sat)
    for t, d in pieces:
        print(f"  at {t:6.0f} s: {d:5.1f} dB")
    verdict = "signal" if db >= config.SIGNAL_MIN_DB else "no signal"
    print(f"best {db:.1f} dB -> {verdict} (limit {config.SIGNAL_MIN_DB} dB)")


def cmd_passes(args):
    from meteor.passes import find_passes
    print(f"Passes over {config.STATION_NAME} ({config.STATION_LAT}, {config.STATION_LON}) "
          f"in the next {args.hours} h, highest point >= {config.MIN_MAX_ELEVATION} deg "
          f"(local time):")
    for p in find_passes(args.hours):
        minutes = (p["los"] - p["aos"]).total_seconds() / 60
        print(f"  {p['sat']['name']:12s}  {local(p['aos'])} -> {local(p['los'])[-8:]}"
              f"  ({minutes:4.1f} min, max {p['max_elev']:4.1f} deg)")


def cmd_auto(args):
    from meteor.passes import find_passes
    print(f"Automatic mode, station {config.STATION_NAME}. Ctrl+C to stop.")
    while True:
        now = datetime.now(timezone.utc)
        # next pass that still has at least 2 minutes to go
        coming = [p for p in find_passes(24) if p["los"] - now > timedelta(minutes=2)]
        if not coming:
            print("No good pass in the next 24 h, checking again in 1 h.")
            time.sleep(3600)
            continue
        p = coming[0]
        print(f"\nNext: {p['sat']['name']}, {local(p['aos'])} -> {local(p['los'])[-8:]}, "
              f"max elevation {p['max_elev']:.0f} deg")
        # tune the gain a minute before the pass (satellite not up yet)
        wait_until(p["aos"] - timedelta(seconds=60), "pass starts in 1 min,")
        from meteor.gain import choose_gain
        gain = choose_gain(p["sat"]["freq_hz"])
        wait_until(p["aos"], "pass starts")
        seconds = (p["los"] - datetime.now(timezone.utc)).total_seconds()
        try:
            record_and_decode(p["sat"], seconds, decode=not args.no_decode, gain=gain)
        except Exception as e:                     # keep going with the next pass
            print(f"ERROR during this pass: {e}")
            from meteor.notify import notify
            notify("Pass failed", f"{p['sat']['name']}: {e}")
            print("Trying again in 30 s. Check the dongle: unplug it, plug it back in.")
            time.sleep(30)
        if args.once:
            break


def cmd_record(args):
    sat = find_satellite(args.sat)
    if args.at:
        hh, mm = (int(x) for x in args.at.split(":"))
        start = datetime.now().astimezone().replace(hour=hh, minute=mm, second=0, microsecond=0)
        if start < datetime.now().astimezone():
            start += timedelta(days=1)                  # that time today is past: tomorrow
        wait_until(start.astimezone(timezone.utc), "recording starts")
    record_and_decode(sat, args.minutes * 60, decode=not args.no_decode, force=args.force)


def main():
    ap = argparse.ArgumentParser(prog="python -m meteor",
                                 description="Meteor-M2 LRPT receiver")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("decode", help="decode a recorded IQ .wav into images")
    p.add_argument("wav", help="stereo IQ wav (left = I, right = Q)")
    p.add_argument("--start", type=float, default=0, help="start at this second")
    p.add_argument("--duration", type=float, default=None, help="decode only this many seconds")
    p.add_argument("--sat", help="which satellite (symbol rate, and orbit for the map)")
    p.add_argument("--modulation", choices=["qpsk", "oqpsk"],
                   help="overrides the satellite's own (config.SATELLITES)")
    p.add_argument("--date", help="UTC date of the pass for the map, e.g. 2026-12-09 "
                   "(read from the file name if it starts with YYYYMMDD_HHMM)")
    p.add_argument("--time-offset", type=float, help="seconds to shift the map along "
                   "the track (overrides config.GEOREF_TIME_OFFSET_S)")
    p.add_argument("--rgb", help="RGB recipes, comma separated, e.g. composite,thermal "
                   "(default: config.RGB_RECIPES)")
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser("check", help="quick test: is there a Meteor signal in a .wav?")
    p.add_argument("wav")
    p.add_argument("--sat", help="which satellite, e.g. 'M2 4' (default: read "
                   "from the file name)")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("gain", help="test the automatic gain choice (dongle needed)")
    p.add_argument("--sat", default=config.SATELLITES[0]["name"])
    p.set_defaults(func=cmd_gain)

    p = sub.add_parser("passes", help="list the next passes over your station")
    p.add_argument("--hours", type=float, default=24)
    p.set_defaults(func=cmd_passes)

    p = sub.add_parser("auto", help="wait for each pass, record it, decode it")
    p.add_argument("--once", action="store_true", help="stop after one pass")
    p.add_argument("--no-decode", action="store_true", help="only record")
    p.set_defaults(func=cmd_auto)

    p = sub.add_parser("record", help="record at a given time (no TLE needed)")
    p.add_argument("--at", help="start time HH:MM, local (default: now)")
    p.add_argument("--minutes", type=float, required=True, help="how long to record")
    p.add_argument("--sat", default=config.SATELLITES[0]["name"],
                   help="which satellite profile (frequency, symbol rate)")
    p.add_argument("--no-decode", action="store_true", help="only record")
    p.add_argument("--force", action="store_true", help="decode even if the signal check fails")
    p.set_defaults(func=cmd_record)

    args = ap.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
