"""Steps 1-5: resampling, filter, carrier, timing, tracking."""
import numpy as np

from meteor.carrier import coarse_freq_offset, derotate
from meteor.fast import (dd_carrier_tracking_fast, derotate_lowmem,
                         gardner_timing_fast, matched_filter_lowmem)
from meteor.io import load_iq_segment
from meteor.resample import matched_filter, resample_to_sps, rrc_taps
from meteor.timing import gardner_timing, to_2sps
from meteor.tracking import dd_carrier_tracking, evm
from transmitter import FS, SYMBOL_RATE, save_wav, symbols_to_iq


def random_qpsk(n, seed=1):
    bits = np.random.default_rng(seed).choice([-1.0, 1.0], (n, 2))
    return bits[:, 0] + 1j * bits[:, 1]


def test_wav_piece_is_the_right_piece(tmp_path):
    t = np.arange(FS) / FS
    save_wav(tmp_path / "x.wav", t * np.exp(2j * np.pi * 1000 * t))   # grows with time
    fs, iq = load_iq_segment(tmp_path / "x.wav", 0.5, 0.25)
    assert fs == FS and len(iq) == FS // 4
    assert np.isclose(np.abs(iq[0]), 0.5 / 0.75, atol=0.01)     # starts at 0.5 s
    assert np.isclose(np.abs(iq).max(), 1)                      # normalized


def test_two_rrc_filters_give_no_interference_between_symbols():
    """Transmit filter + matched filter = 1 at its own symbol, 0 at the others."""
    sps = 8
    taps = rrc_taps(sps, 32, 0.6)
    both = np.convolve(taps, taps)
    at_symbols = both[len(taps) - 1 - 10 * sps:len(taps) + 10 * sps:sps]
    wanted = np.zeros(21)
    wanted[10] = 1
    assert np.allclose(at_symbols, wanted, atol=1e-3)


def test_resampler_gives_4_samples_per_symbol():
    tone = np.exp(2j * np.pi * 5000 * np.arange(FS) / FS)       # 1 second
    out, fs = resample_to_sps(tone, FS, SYMBOL_RATE, 4)
    assert fs == 4 * SYMBOL_RATE and len(out) == fs
    peak = np.argmax(np.abs(np.fft.fft(out)))                   # 1 s -> 1 Hz per bin
    assert peak == 5000


def test_carrier_offset_is_found():
    iq = symbols_to_iq(random_qpsk(60_000), offset_hz=1234, drift_hz_s=0)
    found = coarse_freq_offset(iq, FS)
    assert abs(found - 1234) < 1
    assert abs(coarse_freq_offset(derotate(iq, FS, found), FS)) < 1


def test_loops_lock_on_clean_qpsk():
    """Offset, drift and a little noise: the 4 points must come out sharp."""
    iq = symbols_to_iq(random_qpsk(60_000), es_n0_db=20)
    iq, fs = resample_to_sps(iq, FS, SYMBOL_RATE, 4)
    iq = matched_filter(iq, 4)
    iq = derotate(iq, fs, coarse_freq_offset(iq, fs))
    symbols = dd_carrier_tracking(gardner_timing(to_2sps(iq, 4)))
    assert abs(len(symbols) - 60_000) < 20                      # 1 output per symbol
    assert evm(symbols[20_000:]) < 15                           # noise alone: 10 %


def test_fast_copies_match_the_readable_ones():
    iq = symbols_to_iq(random_qpsk(20_000))
    iq, fs = resample_to_sps(iq, FS, SYMBOL_RATE, 4)
    a, b = matched_filter(iq, 4), matched_filter_lowmem(iq, 4)
    assert np.allclose(a, b, atol=1e-9)
    assert np.array_equal(derotate(a, fs, 321.0), derotate_lowmem(a, fs, 321.0))
    a2 = to_2sps(a, 4)
    sym = gardner_timing(a2)
    assert np.allclose(sym, gardner_timing_fast(a2), atol=1e-12)
    assert np.allclose(dd_carrier_tracking(sym), dd_carrier_tracking_fast(sym), atol=1e-9)


def test_carrier_loop_survives_noise():
    """At 4 dB the loop must keep the right corner of the QPSK square. With the
    old beta = 0.001 it swung too much and kept slipping to another one."""
    sent = random_qpsk(100_000)
    rng = np.random.default_rng(2)
    noise = rng.normal(size=(len(sent), 2)) @ [1, 1j] * np.sqrt(1 / 10 ** 0.4)
    turning = np.exp(2j * np.pi * 1e-5 * np.arange(len(sent)))     # small offset left
    got = dd_carrier_tracking_fast(sent * turning + noise)
    angle = np.angle(np.mean((got * np.conj(sent))[20_000:].reshape(-1, 1000), axis=1))
    assert np.ptp(np.unwrap(angle)) < 0.5                      # radians, a slip is 1.57
