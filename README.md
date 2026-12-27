# satellite-rx: a Meteor-M2 LRPT weather satellite receiver

A receiver for the Russian Meteor-M2 3 and Meteor-M2 4 weather satellites
(LRPT, 137.9 MHz, OQPSK/QPSK 72k), written from scratch in Python / NumPy / SciPy.
It turns a recording of the radio signal (IQ) into weather images.

![Italy and the central Mediterranean seen by Meteor-M2 4](docs/example_map.png)

*My own reception: Meteor-M2 4, 27 December 2026, 14:20 local time, with an
RTL-SDR. The coastlines and borders are drawn by the program. The grey bands
are parts where the signal faded.*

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
| Is there a signal in a recording? | `python -m meteor check recordings/x.wav` |
| Test the automatic gain (dongle needed) | `python -m meteor gain` |

Add `-h` to any command to see its options (`python -m meteor auto -h`).

### decode

Decodes an IQ `.wav` (stereo: left = I, right = Q, any sample rate) into a
pass folder, `output/<time>_<name>/`:

| File | What |
|---|---|
| `channel_64.png` ... | each channel, black gaps from lost frames filled |
| `composite.png` | the original false colour (R=G=ch2, B=ch1) |
| `vegetation.png`, `day_clouds.png`, `thermal.png`, `natural.png` | RGB recipes (section 5) |
| `composite_overlay.png`, `thermal_overlay.png` | the original strip with coastlines and borders drawn on it |
| `map_composite.png`, `map_thermal.png` | the picture redrawn on a north-up latitude/longitude map |
| `quicklook.jpg` | small preview, for skimming past passes |
| `log.txt` | satellite, time, frames received / passing Reed-Solomon, EVM, % of each channel received, products |

- `--start 40 --duration 10` decodes only seconds 40 to 50 (quick test).
- `--sat "M2 4"` uses that satellite's settings, and its orbit for the map.
- `--date 2026-12-09` the UTC date of the pass, for the map. Recordings
  made by `auto`/`record` have it in their name, so you don't need it then.
- `--rgb composite,thermal` makes only these recipes.
- `--time-offset 12` shifts the map along the track (see section 6).

Maps need `--sat` and a date. The sample recording's date is unknown; to
see its map (the Netherlands and Denmark) use the values I fitted to its
coastlines: `python -m meteor decode data/LRPT_16-29-02_137900kHz.wav --sat "M2 3" --modulation qpsk --date 2026-11-03 --time-offset 450`.

A weak pass still gives pictures: whatever decoded is saved, and `log.txt`
says how complete it is. Long gaps are painted flat grey (not invented),
short ones (up to `FILL_MAX_LINES`) are interpolated from the rows above
and below.

It works through the file in 60-second chunks and needs about 1.1 GB of
RAM, whatever the length. Decoding takes about 25 s per minute of
recording, plus up to a minute or two for the maps.

### passes

Prints the passes of the next 24 hours, in your local time. The orbit data
(TLEs) comes from Celestrak (SatNOGS as backup) and is kept in `data/tle/`;
it is downloaded again only when that copy is older than `TLE_MAX_AGE_H`
(12 h), and the old copy is used when there is no internet (fine for a few
days; it warns when a TLE is over a week old). Use it to check your location and the internet connection
without the dongle.

### auto

1. downloads the TLEs and finds the next pass that reaches at least
   `MIN_MAX_ELEVATION` (20 degrees) in the sky,
2. waits (prints a countdown, leave the terminal open),
3. one minute before the pass, picks the gain (section 4),
4. records from rise to set into `recordings/YYYYMMDD_HHMM_METEOR-M2-x.wav`,
5. checks in a few seconds that there is a Meteor signal at all
   (`meteor/detect.py`); if not, it keeps the recording but skips decoding,
6. decodes it into `output/YYYYMMDD_HHMM_METEOR-M2-x/`,
7. tells you: a desktop pop-up (`notify-send`) and one line in
   `output/passes.txt` (`tail -f output/passes.txt` to follow it),
8. goes on with the next pass. Ctrl+C stops it. An error in one pass is
   reported and `auto` carries on.

`--once` stops after one pass, `--no-decode` only records.
Your laptop must not go to sleep while it waits.

### record (manual fallback)

Records at the time you give (local time, `HH:MM`; without `--at` it starts
now) for `--minutes`, then checks for a signal and decodes (`--force`
decodes even without signal). Doesn't need the internet: take the times
from any pass-prediction website or app. `--sat "M2 4"` picks the frequency
and symbol rate of that satellite (default: the first one in `config.py`).

## 4. First live test (when the dongle is plugged in)

The capture and the gain tuning have been tested only with a simulated
dongle so far, so do this the first time:

1. `rtl_test` (Ctrl+C after a few seconds): the dongle is found.
2. `python -m meteor gain`: the gain test. It prints one line per gain, from
   high to low, and picks the first that doesn't clip, e.g.
   ```
   gain 49.6 dB: level 79.1 %, clipped 46.3 %
   gain 44.5 dB: level 63.0 %, clipped 18.8 %
   gain 40.2 dB: level 28.0 %, clipped  0.010 %  <- OK, using this
   ```
   What to look for: the level should fall as the gain falls, and the
   chosen gain should usually be 30-45 dB with the antenna connected.
   If it says `every gain clips`, a strong transmitter nearby overloads the
   dongle (an FM band-stop filter helps). If it fails, `auto` uses
   `GAIN_FALLBACK` (40 dB).
3. `python -m meteor record --minutes 0.5 --no-decode`: makes a 30 s file
   in `recordings/`. If you see `rtl_sdr gave no samples`, the dongle is
   busy (close SDR++) or not plugged in.
4. `python -m meteor passes`: pick the next high pass.
5. `python -m meteor auto --once`: tunes, records, decodes that one pass.
6. Look at `log.txt` and `composite_overlay.png` in its folder. If the
   coastlines are shifted along the flight direction, set
   `GEOREF_TIME_OFFSET_S` in `config.py` (try +-5 s steps with
   `decode ... --time-offset`). It should be close to 0 for live passes.

If a pass records but nothing decodes: run `python -m meteor check` on it,
and open the `.wav` in SDR++ (file source) to look at the signal. You can set
a fixed `SDR_GAIN` (a number) in `config.py` to compare with the tuned one.
Also check the satellite is really transmitting on 137.9 MHz at 72k that
day (see section 6).

## 5. Settings in `meteor/config.py`

| Setting | Meaning |
|---|---|
| `STATION_*` | your location (section 2) |
| `MIN_MAX_ELEVATION` | skip passes lower than this (degrees) |
| `HORIZON_DEG` | start/stop recording at this elevation |
| `SATELLITES` | one profile per satellite: name, NORAD id, frequency, symbol rate, enabled |
| `SDR_GAIN` | `"tune"` = choose before each pass (`meteor/gain.py`), a number = fixed dB, 0 = dongle AGC |
| `GAIN_FALLBACK` | gain used if tuning fails |
| `SDR_PPM` | frequency correction of the dongle |
| `CHUNK_S` | seconds decoded at a time (60, ~1.1 GB RAM). 30 needs less RAM, but the image can differ by a few pieces |
| `FILL_GAPS`, `FILL_MAX_LINES` | fill lost pieces; interpolate gaps up to 4 lines (32 rows), longer ones grey |
| `RGB_RECIPES` | which RGB pictures to make |
| `MAKE_MAP`, `MAP_PRODUCTS` | make the map/overlay versions, and of which pictures |
| `GEOREF_TIME_OFFSET_S` | fine shift of the map along the track |
| `SIGNAL_MIN_DB` | signal check limit (14 dB, see `meteor/detect.py`) |
| `NOTIFY` | pop-up + `output/passes.txt` line after each pass |
| `TLE_MAX_AGE_H` | re-download orbit data after this many hours |
| `SDR_SAMPLE_RATE`, `DECIMATION` | rtl_sdr records at 1.5 MS/s, we keep 187.5 kHz |
| `IQ_PATH` | the file used by the study scripts in `scripts/` |

**RGB recipes** (`meteor/products.py`, where you can add your own):

| Recipe | Channels | Shows |
|---|---|---|
| `composite` | R=G=ch2 (65), B=ch1 (64) | the original false colour, no stretch |
| `natural` | R=ch3 (66), G=ch2, B=ch1 | EUMETSAT "natural colour": ice clouds/snow cyan. Only when channel 3 (APID 66) is sent |
| `vegetation` | R=ch1, G=ch2, B=ch1 | plants green, sea dark, clouds white (day) |
| `day_clouds` | R=ch1, G=ch2, B=inverted ch5 (68) | high cold clouds white, low warm clouds yellow (day) |
| `thermal` | inverted ch5 (68) in colour | red = cold high cloud tops, blue = warm ground/sea. Day and night |

Thermal channels are sent warm = bright; the recipes flip them so cold
clouds are bright, as in TV weather pictures. A recipe whose channels are
missing in a pass is skipped.

**Adding a satellite later:** copy one `dict(...)` block in `SATELLITES`,
change name, NORAD id (search the name on celestrak.org), frequency and
symbol rate. `passes` and `auto` pick it up automatically.

## 6. Good to know

- The operators sometimes move a Meteor to 137.1 MHz, switch it to 80k
  mode, or turn LRPT off for a while. Check the current status (for example
  on usradioguy.com or the SatNOGS DB pages of the satellites) and update
  `freq_hz` / `symbol_rate` in `config.py`.
- A 15-minute recording is about 680 MB. Delete old ones in `recordings/`.
- **Cycle slips:** QPSK looks the same turned by 90 degrees, so the carrier
  loop can lock in 4 positions and sometimes jumps between them mid-pass.
  The decoder handles this by trying the rotations (`frames.py`). Some
  satellites avoid the problem with differential coding, but Meteor's 72k
  mode doesn't use it (tested: 0 sync words). `decode_frames_smart` now
  decodes the second rotation only around frames that were lost, which is
  faster and finds the same frames.
- **Speed:** `meteor/fast.py` has faster, lower-memory copies of your
  sample-by-sample loops and the matched filter; the pipeline uses those.
  `python scripts/07_check_fast.py` compares them with your originals. The
  decoded image is pixel-identical to the original `06_decode.py`.
- **Map accuracy:** the map uses the packet time stamps (Moscow time) and
  the TLE. With a fresh TLE it should be within a few km; for old
  recordings the TLE has drifted and the map can be off.
- Coastlines and borders: Natural Earth 1:50m (public domain), packed in
  `meteor/maps/`.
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
  fast.py       faster / low-memory copies of the DSP loops
  pipeline.py   the whole chain on a file, in chunks -> pass folder
  products.py   gap filling, RGB recipes, quicklook
  georef.py     pixel positions on Earth, overlay and map
  maps/         coastlines and borders (Natural Earth)
  oqpsk.py      receiver steps for M2 3 / M2 4 (OQPSK: Q is half a symbol late)
  detect.py     quick "is there a signal?" check
  passes.py     TLE download (cached) + pass prediction
  capture.py    recording from the RTL-SDR
  gain.py       automatic gain choice
  notify.py     pop-up + output/passes.txt
  __main__.py   the commands (python -m meteor ...)
scripts/        01-06: the step-by-step study scripts, 07: fast-vs-original check
data/           sample recording, data/tle/ orbit data
recordings/     your live recordings
output/         images
```
