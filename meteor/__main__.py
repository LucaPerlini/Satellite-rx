"""Command line of the receiver. Run from the project folder:

    python -m meteor decode data/LRPT_16-29-02_137900kHz.wav   # decode a recording
    python -m meteor passes                                    # list next passes
    python -m meteor auto                                      # wait, record, decode (loop)
    python -m meteor record --at 18:42 --minutes 12            # manual recording

Add -h to any command for its options, e.g.  python -m meteor auto -h
"""
import argparse
import os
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


def wait_until(when, what):
    """Sleep until the UTC datetime `when`, printing a countdown now and then."""
    while True:
        left = (when - datetime.now(timezone.utc)).total_seconds()
        if left <= 0:
            return
        if left > 60:
            print(f"  {what} in {left/60:.0f} min ({local(when)})")
        time.sleep(min(left, 600 if left > 1200 else 60))   # Ctrl+C to stop


def record_and_decode(sat, seconds, decode=True):
    """Record `seconds` at the satellite's frequency, then decode the file."""
    from meteor.capture import record_wav
    from meteor.pipeline import decode_file
    os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    sat_tag = sat["name"].replace(" ", "-")
    path = os.path.join(config.RECORDINGS_DIR, f"{stamp}_{sat_tag}.wav")
    print(f"Recording {sat['name']} at {sat['freq_hz']/1e6:.4f} MHz for {seconds/60:.1f} min")
    record_wav(path, sat["freq_hz"], seconds)
    if decode:
        decode_file(path, symbol_rate=sat["symbol_rate"])


# --- the commands ----------------------------------------------------------

def cmd_decode(args):
    from meteor.pipeline import decode_file
    rate = find_satellite(args.sat)["symbol_rate"] if args.sat else config.SYMBOL_RATE
    decode_file(args.wav, symbol_rate=rate, start_s=args.start, duration_s=args.duration)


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
        wait_until(p["aos"], "pass starts")
        seconds = (p["los"] - datetime.now(timezone.utc)).total_seconds()
        record_and_decode(p["sat"], seconds, decode=not args.no_decode)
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
    record_and_decode(sat, args.minutes * 60, decode=not args.no_decode)


def main():
    ap = argparse.ArgumentParser(prog="python -m meteor",
                                 description="Meteor-M2 LRPT receiver")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("decode", help="decode a recorded IQ .wav into images")
    p.add_argument("wav", help="stereo IQ wav (left = I, right = Q)")
    p.add_argument("--start", type=float, default=0, help="start at this second")
    p.add_argument("--duration", type=float, default=None, help="decode only this many seconds")
    p.add_argument("--sat", help="use this satellite's symbol rate from config.py")
    p.set_defaults(func=cmd_decode)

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
    p.set_defaults(func=cmd_record)

    args = ap.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
