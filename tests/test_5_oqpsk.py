"""The OQPSK receiver (M2 3 and M2 4) and the signal check."""
import numpy as np
import pytest

from meteor import config
from meteor.detect import signal_strength
from meteor.fec import qpsk_soft_bits
from meteor.oqpsk import (decode_oqpsk_frames, find_lines, limit_spikes,
                          oqpsk_symbols, undo_differential)
from transmitter import (FS, SYMBOL_RATE, bits_to_symbols, frames_to_bits,
                         random_frames, save_wav, symbols_to_iq, white_noise)

FRAMES = random_frames(45)                                   # about 5 seconds
SYMBOLS = bits_to_symbols(frames_to_bits(FRAMES), oqpsk=True)


def count_frames(iq):
    """How many of the sent frames arrive without a single wrong byte."""
    symbols, _ = oqpsk_symbols(iq, FS, SYMBOL_RATE)
    if symbols is None:
        return 0
    got, _ = decode_oqpsk_frames(qpsk_soft_bits(symbols))
    sent = {f.tobytes() for f in FRAMES}
    return sum(f.tobytes() in sent for f in got)


def test_undo_differential():
    data = np.random.default_rng(0).integers(0, 2, 1000)
    sent = np.cumsum(data) % 2
    assert np.array_equal(undo_differential(sent)[1:], data[1:])
    assert np.array_equal(undo_differential(1 - sent)[1:], data[1:])  # sign is free


def test_lines_give_the_carrier():
    iq = symbols_to_iq(SYMBOLS[:60_000], oqpsk=True, offset_hz=-2500, drift_hz_s=0)
    db, offset = find_lines(iq, FS, SYMBOL_RATE)
    assert db > 20 and abs(offset + 2500) < 3


@pytest.mark.parametrize("es_n0_db, at_least", [(12, 43), (4, 43)])
def test_frames_with_noise(es_n0_db, at_least):
    iq = symbols_to_iq(SYMBOLS, oqpsk=True, es_n0_db=es_n0_db)
    assert count_frames(iq) >= at_least                      # of 45, edges may go


def test_frames_with_electrical_spikes():
    """1 sample in 300 gets a huge spike, like from a charger or a motor."""
    iq = symbols_to_iq(SYMBOLS, oqpsk=True, es_n0_db=8)
    rng = np.random.default_rng(3)
    hit = rng.random(len(iq)) < 1 / 300
    iq[hit] += 40 * np.exp(2j * np.pi * rng.random(hit.sum()))
    assert count_frames(iq) >= 43
    assert np.abs(limit_spikes(iq)).max() < 2                # spikes are gone


def test_frames_with_a_strong_steady_tone():
    """Interference as strong as the satellite itself, inside its band."""
    iq = symbols_to_iq(SYMBOLS, oqpsk=True, es_n0_db=8)
    iq += np.exp(2j * np.pi * 9000 * np.arange(len(iq)) / FS)
    assert count_frames(iq) >= 43


def test_noise_gives_nothing():
    symbols, _ = oqpsk_symbols(white_noise(5 * FS), FS, SYMBOL_RATE)
    assert symbols is None


def test_signal_check(tmp_path):
    """The limit in config.py must separate noise from a weak signal."""
    sat = config.SATELLITES[0]
    save_wav(tmp_path / "noise.wav", white_noise(5 * FS))
    save_wav(tmp_path / "weak.wav", symbols_to_iq(SYMBOLS, oqpsk=True, es_n0_db=3))
    assert signal_strength(tmp_path / "noise.wav", sat=sat)[0] < config.SIGNAL_MIN_DB
    assert signal_strength(tmp_path / "weak.wav", sat=sat)[0] > config.SIGNAL_MIN_DB
