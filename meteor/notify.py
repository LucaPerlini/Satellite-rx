"""Tell you when a pass is done.

Two ways, both switched by config.NOTIFY:
  1. one line appended to output/passes.txt (works everywhere; watch it with
     `tail -f output/passes.txt` in another terminal),
  2. a desktop pop-up, if your system has a way to show one:
     Linux `notify-send` (installed on Linux Mint), macOS `osascript`.
     If neither exists, nothing happens: the line in passes.txt is enough.
"""
import os
import shutil
import subprocess
from datetime import datetime

from meteor import config


def notify(title, text):
    if not config.NOTIFY:
        return
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(config.OUTPUT_DIR, "passes.txt"), "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}  {title}: {text}\n")
    try:
        if shutil.which("notify-send"):
            subprocess.run(["notify-send", "-a", "meteor-rx", title, text], timeout=10)
        elif shutil.which("osascript"):
            subprocess.run(["osascript", "-e",
                            f'display notification "{text}" with title "{title}"'], timeout=10)
    except Exception:
        pass                       # a failed pop-up must never stop a pass


def pass_summary(s):
    """One line from the summary dict that pipeline.decode_file returns."""
    if not s["channels"]:
        return f"{s['satellite']}: nothing decoded ({s['frames_ok']} frames)"
    pct = 100 * s["frames_ok"] / max(s["frames_expected"], 1)
    return (f"{s['satellite']}: {pct:.0f} % of frames, channels "
            f"{', '.join(map(str, s['channels']))} -> {s['folder']}")
