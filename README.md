# satellite-rx: a Meteor-M2 weather satellite receiver

This receiver turns the radio signal of the Russian weather satellites Meteor-M2 3
and Meteor-M2 4 (LRPT, 137.9 MHz) into pictures and maps. It is Python with NumPy
and SciPy, and the whole chain from radio samples to pixels is in this repository:
there is no GNU Radio and no ready-made decoder behind it.

I built this with the help of an AI assistant.

![Italy and the central Mediterranean seen by Meteor-M2 4](docs/example_map.png)

*My own reception: Meteor-M2 4, 27 December 2026, 14:20 local time, with an RTL-SDR
dongle in Italy. The program draws the coastlines and borders from the satellite's
orbit. The grey bands are parts where the signal faded.*

## Results

| | My own pass | Sample recording |
|---|---|---|
| What it is | Meteor-M2 4, received by me on 27 December 2026 | A clean recording that I did **not** receive, used as a reference |
| Modulation | OQPSK, 72 000 symbols/s | QPSK, 72 000 symbols/s |
| Frames passing Reed-Solomon | 1751, all between minutes 4 and 9 of the recording | 949 of about 951 |
| Best minute | 553 of about 553 frames | 552 of about 553 frames |
| Picture received | 85 to 87 % of each channel | 98 % of each channel |
| EVM (error vector magnitude) | 43 % (median of the minutes with frames) | 23 to 27 % |

In the best minute of my own pass the symbols are still very noisy (EVM 41 %), yet every
frame is recovered. That is the error correction at work.

## How it works

![Block diagram in four stages: capture, demodulate, correct errors, build the picture](docs/block_diagram.svg)

The diagram shows the OQPSK path that Meteor-M2 3 and M2 4 need. A QPSK recording
skips the spike and tone limiters and the differential step, and uses a Gardner
timing loop and a decision-directed carrier loop.

| Stage | Files in `meteor/` |
|---|---|
| Capture, gain choice, pass prediction | `capture.py`, `gain.py`, `passes.py` |
| Demodulate OQPSK | `oqpsk.py`, `resample.py` |
| Demodulate QPSK | `resample.py`, `carrier.py`, `timing.py`, `tracking.py` (`compiled.py` has fast versions of the loops) |
| Correct errors, build packets | `fec.py`, `frames.py` |
| Pictures and maps | `image.py`, `products.py`, `georef.py` |
| Run everything | `pipeline.py`, `__main__.py`, settings in `config.py` |

## From a ring to four points (QPSK)

These three plots show the sample recording, **not my own reception**, because it is
clean enough to see each step. Darker means more symbols.

![Three constellation plots: a filled ring, a clean ring, four separate points](docs/constellation_qpsk_sample.png)

1. **Matched filter.** The samples are taken at arbitrary moments, and the leftover
   carrier frequency spins the points into a ring.
2. **Gardner timing recovery.** Each symbol is now read at its centre, so the inside of
   the ring is empty. Gardner works without knowing the carrier phase, so it can run
   before the carrier is locked.
3. **Carrier loop.** The rotation is removed and the four QPSK points appear.

## Two problems my own recordings showed

### 1. The satellites send OQPSK, not QPSK

Meteor-M2 3 and M2 4 delay Q by half a symbol. A QPSK receiver reads I and Q at the same
moment, so it always catches one of them in the middle of a change. Both plots below show
the same 30 seconds of my pass.

![Two constellation plots of the same signal: a disc when read as QPSK, four groups when read as OQPSK](docs/constellation_oqpsk_own_pass.png)

To find the carrier and the timing, the receiver squares the signal. For OQPSK this gives
two sharp lines, one symbol rate (72 kHz) to each side of twice the carrier frequency *f*:

![Spectrum of the squared signal with two lines at -77.4 and +66.6 kHz](docs/oqpsk_two_lines.png)

The point halfway between the lines gives the carrier frequency, here
(−77.4 + 66.6) / 2 / 2 = −2.7 kHz. Their phases give the carrier phase and the symbol
timing, so one measurement does the work of both loops.

### 2. Local noise was stronger than the satellite

My first decode of this pass gave only 140 good frames. Short electrical spikes and steady
interference tones were hiding the signal. Three changes raised that to 1751 frames from
the same recording:

- a **spike limiter**, which turns down samples much larger than the median. OQPSK carries
  its data in the phase, so little is lost;
- a **tone limiter**, which does the same for narrow peaks in the spectrum;
- a **Doppler tracker**, which looks for a line whose frequency keeps falling, as a passing
  satellite's does. Interference stays where it is.

![Good frames in each minute of the recording, before and after the changes](docs/frames_before_after.png)

## More pictures from my own pass

| Vegetation (near infrared shown as green) | Channel 4, mid infrared (3.5 to 4.1 µm) |
|---|---|
| ![Southern Italy and the Balkans, land in green](docs/own_pass_vegetation.jpg) | ![The same area in mid infrared](docs/own_pass_infrared.jpg) |

*Both are turned north up, because the satellite was flying north. The infrared contrast
is stretched. Coloured blocks are places where only one of the two channels arrived.*

## Speed and tests

Python is slow at loops that handle one symbol at a time, so numba compiles the three
slowest ones to machine code. The easy-to-read versions stay in the repository, and the
receiver uses `fast.py` and `fec.py` instead when numba is missing.

| Loop | Readable version | Compiled | Speed-up |
|---|---|---|---|
| Gardner timing | 3327 ns per symbol | 46 ns | 73× |
| Carrier loop | 10 235 ns per symbol | 37 ns | 275× |
| Viterbi decoder | 1765 ns per symbol | 54 ns | 33× |

My whole 15-minute pass now decodes in 3 min 46 s, maps included, with at most 1.9 GB of
memory. All times are from one run on a laptop with an Intel i5-6300U, and change a little
from run to run. `python scripts/09_speed.py` measures the loops again.

There are 73 tests. `tests/transmitter.py` is a small Meteor satellite in software: it
sends known frames and pictures, and the tests compare them with what the receiver gets.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Try it

```bash
git clone https://github.com/LucaPerlini/Satellite-rx.git
cd Satellite-rx
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m meteor passes                  # the next passes over your station
python -m meteor decode recording.wav --sat "M2 4"
python -m meteor auto                    # wait, record, decode, repeat (dongle needed)
```

Recordings are too large for git, so you need your own IQ `.wav` (stereo: left = I,
right = Q). Set your location in `meteor/config.py` first. The
[usage guide](docs/usage.md) has every command and setting.

`scripts/01` to `06` go through the QPSK receiver one step at a time, and
`scripts/08_readme_figures.py` draws the plots on this page.

## Limits

- It records first and decodes afterwards. It does not decode live.
- I have one good pass of my own so far. Of my other four recordings, one gave a short
  night strip (117 frames) and three gave nothing.
- The map treats the Earth as a sphere, and its accuracy depends on how fresh the orbit
  data is.
- Gaps of up to 32 rows are interpolated from the rows around them. Longer gaps are
  painted grey.

## Sources

- CCSDS 131.0-B, *TM Synchronization and Channel Coding*
- [medet](https://github.com/artlav/meteor_decoder) by artlav, the reference for the
  Meteor-specific constants and the picture format
- Orbit data from [CelesTrak](https://celestrak.org) and [SatNOGS](https://db.satnogs.org),
  computed with [Skyfield](https://rhodesmill.org/skyfield/)
- Coastlines and borders: [Natural Earth](https://www.naturalearthdata.com), public domain
