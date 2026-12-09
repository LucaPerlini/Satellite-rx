# satellite-rx: a Meteor-M2 LRPT weather satellite receiver

A receiver for the Russian Meteor-M2 3 and Meteor-M2 4 weather satellites
(LRPT, 137.9 MHz, QPSK 72k), written from scratch in Python / NumPy / SciPy.
It turns a recording of the radio signal (IQ) into weather images.

```
RTL-SDR -> IQ .wav -> resample, matched filter, carrier, timing, tracking
        -> Viterbi, sync, Reed-Solomon -> packets -> images (PNG)
```

## 1. Setup (once)

```bash
cd ~/meteor-rx
python3 -m venv .venv            # skip if .venv already exists
source .venv/bin/activate        # do this in every new terminal
pip install -r requirements.txt  # numpy, scipy, matplotlib, pillow, skyfield
sudo apt install rtl-sdr         # the rtl_sdr command (only for live capture)
```

Check that the dongle is seen (with it plugged in): `rtl_test` should say
`Found 1 device(s)`. Stop it with Ctrl+C.

## 2. Set your location

Open `meteor/config.py` and change these lines (default: Fano, Italy):

```python
STATION_NAME = "Rome, Italy"
STATION_LAT = 41.896      # degrees, positive = North
STATION_LON = 12.473      # degrees, positive = East
STATION_ELEV_M = 12       # metres above sea level
```
Tip: right-click a spot in Google Maps or OpenStreetMap to read its latitude
and longitude. That's the only thing pass prediction needs.

## 3. The commands

Always run them from the project folder, with the venv active.

| What | Command |
|---|---|
| Decode a recording | `python -m meteor decode data/LRPT_16-29-02_137900kHz.wav` |
| List the next passes | `python -m meteor passes` |
| Fully automatic: wait, record, decode, repeat | `python -m meteor auto` |
| Record at a time you choose (no internet needed) | `python -m meteor record --at 20:50 --minutes 15` |

Add `-h` to any command to see its options (`python -m meteor auto -h`).

### decode

Decodes an IQ `.wav` (stereo: left = I, right = Q, any sample rate) and
saves the images in `output/<file name>/`: `channel_64.png`,
`channel_65.png`, ... and `composite.png` (false colour).

- `--start 40 --duration 10` decodes only seconds 40 to 50 (quick test).
- `--sat "M2 4"` uses that satellite's symbol rate from `config.py`.

It works through the file in 60-second chunks, so a whole 15-minute pass
needs about 1.5 GB of RAM instead of 20 GB+. Expect about 1 minute of
decoding per minute of recording. Chunks with no signal (satellite still
low on the horizon) are skipped.

### passes

Downloads fresh orbit data (TLEs) from Celestrak (SatNOGS as backup), keeps
a copy in `data/tle/` and prints the passes of the next 24 hours, in your
local time. Use it to check your location and the internet connection
without the dongle.

### auto

1. downloads the TLEs and finds the next pass that reaches at least
   `MIN_MAX_ELEVATION` (20 degrees) in the sky,
2. waits (prints a countdown, leave the terminal open),
3. records from rise to set into `recordings/YYYYMMDD_HHMM_METEOR-M2-x.wav`,
4. decodes it into `output/YYYYMMDD_HHMM_METEOR-M2-x/`,
5. goes on with the next pass. Ctrl+C stops it.

`--once` stops after one pass, `--no-decode` only records.
Your laptop must not go to sleep while it waits.

### record (manual fallback)

Records at the time you give (local time, `HH:MM`; without `--at` it starts
now) for `--minutes`, then decodes. Doesn't need the internet: take the times
from any pass-prediction website or app. `--sat "M2 4"` picks the frequency
and symbol rate of that satellite (default: the first one in `config.py`).

## 4. First live test (when the dongle is plugged in)

The capture step has been tested only with a simulated dongle so far, so do
this the first time:

1. `rtl_test` (Ctrl+C after a few seconds): the dongle is found.
2. `python -m meteor record --minutes 0.5 --no-decode`: makes a 30 s file
   in `recordings/`. If you see `rtl_sdr gave no samples`, the dongle is
   busy (close SDR++) or not plugged in.
3. `python -m meteor passes`: pick the next high pass.
4. `python -m meteor auto --once`: records and decodes that one pass.

If a pass records but nothing decodes: open the `.wav` in SDR++ (file
source) and look at the signal. Too weak: raise `SDR_GAIN` in `config.py`
(max ~49). Flat-topped or lots of spurs: lower it. Also check the satellite
is really transmitting on 137.9 MHz at 72k that day (see section 6).

## 5. Settings in `meteor/config.py`

| Setting | Meaning |
|---|---|
| `STATION_*` | your location (section 2) |
| `MIN_MAX_ELEVATION` | skip passes lower than this (degrees) |
| `HORIZON_DEG` | start/stop recording at this elevation |
| `SATELLITES` | one profile per satellite: name, NORAD id, frequency, symbol rate, enabled |
| `SDR_GAIN`, `SDR_PPM` | dongle gain (0 = automatic) and frequency correction |
| `SDR_SAMPLE_RATE`, `DECIMATION` | rtl_sdr records at 1.5 MS/s, we keep 187.5 kHz |
| `IQ_PATH` | the file used by the study scripts in `scripts/` |

**Adding a satellite later:** copy one `dict(...)` block in `SATELLITES`,
change name, NORAD id (search the name on celestrak.org), frequency and
symbol rate. `passes` and `auto` pick it up automatically.

## 6. Good to know

- The operators sometimes move a Meteor to 137.1 MHz, switch it to 80k
  mode, or turn LRPT off for a while. Check the current status (for example
  on usradioguy.com or the SatNOGS DB pages of the satellites) and update
  `freq_hz` / `symbol_rate` in `config.py`.
- A 15-minute recording is about 680 MB. Delete old ones in `recordings/`.
- How the capture works: `rtl_sdr` records 8-bit IQ at 1.5 MS/s,
  `meteor/capture.py` low-pass filters it to +-80 kHz and keeps 1 sample in
  8, giving a 16-bit stereo wav at 187 500 Hz, the same format as the sample
  recording.

## Project layout

```
meteor/
  config.py     all settings (location, satellites, SDR)
  io.py         load_iq, load_iq_segment, plots
  resample.py   resample + RRC matched filter        (step 2)
  carrier.py    coarse frequency offset              (step 3)
  timing.py     Gardner timing recovery              (step 4)
  tracking.py   carrier tracking loop + EVM          (step 5)
  fec.py        soft bits, Viterbi, Reed-Solomon     (step 6)
  frames.py     sync, frames, packets                (step 6)
  image.py      MSU-MR image decoding                (step 6)
  pipeline.py   the whole chain on a file, in chunks
  passes.py     TLE download + pass prediction
  capture.py    recording from the RTL-SDR
  __main__.py   the commands (python -m meteor ...)
scripts/        01-06: the step-by-step study scripts
data/           sample recording, data/tle/ orbit data
recordings/     your live recordings
output/         images
```
